"""CPU unit tests for colab_maple_v4_shortopd_shootout safety guards and math."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ENGINE_DIR = Path(__file__).resolve().parent.parent / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from colab_maple_v4_shortopd_shootout import (
    MaskingRouterWrapper,
    compute_cached_topk_fkl_loss,
    detect_model_moe_config,
    run_recovery_stage,
)


def test_detect_model_moe_config_olmoe_and_qwen_keys() -> None:
    olmoe_stub = SimpleNamespace(
        config=SimpleNamespace(model_type="olmoe", num_experts=64, num_experts_per_tok=8)
    )
    parsed_olmoe = detect_model_moe_config(olmoe_stub)
    assert parsed_olmoe == {"num_experts": 64, "top_k": 8, "norm_topk_prob": False}

    qwen_stub = SimpleNamespace(
        config=SimpleNamespace(model_type="qwen3_moe", n_routed_experts=128, num_selected_experts=8, norm_topk_prob=True)
    )
    parsed_qwen = detect_model_moe_config(qwen_stub)
    assert parsed_qwen == {"num_experts": 128, "top_k": 8, "norm_topk_prob": True}


def test_masking_router_wrapper_sets_dropped_logits_to_neg_inf() -> None:
    base_gate = nn.Linear(4, 5, bias=False)
    wrapper = MaskingRouterWrapper(base_gate)
    hidden = torch.randn(3, 4)
    wrapper.keep_mask = torch.tensor([True, False, True, False, True])
    masked_logits = wrapper(hidden)
    assert torch.isneginf(masked_logits[:, 1]).all()
    assert torch.isneginf(masked_logits[:, 3]).all()
    assert torch.isfinite(masked_logits[:, [0, 2, 4]]).all()


def test_cached_topk_fkl_matches_exact_full_vocab_when_k_equals_vocab() -> None:
    torch.manual_seed(0)
    student_logits = torch.randn(7, 11, requires_grad=True)
    teacher_logits = torch.randn(7, 11)
    teacher_lp = F.log_softmax(teacher_logits, dim=-1)
    topk_lp, topk_idx = torch.topk(teacher_lp, k=11, dim=-1)

    approx_fkl, stats = compute_cached_topk_fkl_loss(student_logits, topk_idx, topk_lp, temperature=1.3)

    p_ref = F.softmax(teacher_logits / 1.3, dim=-1)
    log_p_ref = F.log_softmax(teacher_logits / 1.3, dim=-1)
    log_q_ref = F.log_softmax(student_logits / 1.3, dim=-1)
    exact_fkl = (p_ref * (log_p_ref - log_q_ref)).sum(dim=-1).mean() * (1.3 ** 2)

    assert torch.allclose(approx_fkl, exact_fkl, atol=1e-5)
    assert stats["active_tokens"] == 7.0
    approx_fkl.backward()
    assert student_logits.grad is not None and torch.isfinite(student_logits.grad).all()


def test_run_recovery_stage_refuses_self_distillation() -> None:
    tiny_model = nn.Linear(4, 4)
    with pytest.raises(ValueError, match="distinct modules"):
        run_recovery_stage(
            student=tiny_model,
            teacher=tiny_model,
            cached_teacher_topk=None,
            cal_seqs=[[0, 1]],
            val_seqs=[[0, 1]],
            val_teacher_lp=[],
            steps=1,
            on_policy=False,
            rollout_new_tokens=4,
            learning_rate=1e-4,
            reverse_kl_mix=0.0,
            trainable_mode="trunk",
            eos_token_id=0,
            device=torch.device("cpu"),
            label="self-distill-guard",
        )
