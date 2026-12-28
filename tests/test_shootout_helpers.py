"""CPU unit tests for colab_maple_v4_shortopd_shootout fused-3D and safety helpers."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

ENGINE_DIR = Path(__file__).resolve().parent.parent / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from colab_maple_v4_shortopd_shootout import (
    MaskingRouterWrapper,
    detect_model_moe_config,
    find_moe_layers,
    physically_slice_model_for_recovery,
    run_recovery_round_exact,
)


class _FakeTopKRouter(nn.Module):
    def __init__(self, num_experts: int, hidden_dim: int, top_k: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.weight = nn.Parameter(torch.randn(num_experts, hidden_dim))


class _FakeFusedExperts(nn.Module):
    def __init__(self, num_experts: int, hidden_dim: int, inter_dim: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter_dim, hidden_dim))
        self.down_proj = nn.Parameter(torch.randn(num_experts, hidden_dim, inter_dim))
        self.act_fn = nn.SiLU()


def test_detect_model_moe_config_olmoe_and_granite_keys() -> None:
    olmoe_stub = SimpleNamespace(
        config=SimpleNamespace(model_type="olmoe", num_experts=64, num_experts_per_tok=8)
    )
    assert detect_model_moe_config(olmoe_stub) == {
        "num_experts": 64,
        "top_k": 8,
        "norm_topk_prob": False,
        "topk_before_softmax": False,
    }

    granite_stub = SimpleNamespace(
        config=SimpleNamespace(model_type="granitemoe", num_local_experts=40, num_experts_per_tok=8)
    )
    assert detect_model_moe_config(granite_stub) == {
        "num_experts": 40,
        "top_k": 8,
        "norm_topk_prob": True,
        "topk_before_softmax": True,
    }


def test_masking_router_wrapper_handles_tuple_and_masks_dropped_experts() -> None:
    base_gate = _FakeTopKRouter(num_experts=5, hidden_dim=4, top_k=2)
    wrapper = MaskingRouterWrapper(
        base_gate=base_gate,
        top_k=2,
        norm_topk_prob=True,
        topk_before_softmax=False,
        returns_tuple=True,
    )
    wrapper.keep_mask = torch.tensor([True, False, True, False, True])
    logits, weights, indices = wrapper(torch.randn(3, 4))
    assert torch.isneginf(logits[:, 1]).all()
    assert torch.isneginf(logits[:, 3]).all()
    assert not ((indices == 1) | (indices == 3)).any()
    assert torch.allclose(weights.sum(dim=-1), torch.ones(3), atol=1e-5)


def test_find_and_physically_slice_fused3d_granite_style() -> None:
    moe_block = nn.Module()
    moe_block.router = _FakeTopKRouter(num_experts=6, hidden_dim=4, top_k=2)
    moe_block.experts = _FakeFusedExperts(num_experts=6, hidden_dim=4, inter_dim=3)
    layer = nn.Module()
    layer.block_sparse_moe = moe_block
    fake_model = nn.Module()
    fake_model.layers = nn.ModuleList([layer])

    handles = find_moe_layers(fake_model, topk_before_softmax=True)
    assert len(handles) == 1
    assert handles[0].gate_attr == "router"
    assert handles[0].experts_style == "fused3d"

    orig_e4 = moe_block.experts.down_proj.data[4].clone()
    physically_slice_model_for_recovery(fake_model, handles, {0: [1, 4]}, torch.device("cpu"))
    assert moe_block.router.num_experts == 2
    assert moe_block.experts.num_experts == 2
    assert moe_block.experts.gate_up_proj.shape == (2, 6, 4)
    assert torch.equal(moe_block.experts.down_proj.data[1], orig_e4)


def test_run_recovery_round_refuses_self_distillation() -> None:
    tiny = nn.Linear(4, 4)
    with pytest.raises(ValueError, match="distinct modules"):
        run_recovery_round_exact(
            student=tiny,
            teacher_model_cpu_or_gpu=tiny,
            teacher_on_gpu=False,
            cal_seqs=[[0, 1]],
            val_seqs=[[0, 1]],
            val_teacher_lp=[],
            steps=1,
            num_rounds=1,
            on_policy=False,
            rollout_new_tokens=4,
            learning_rate=1e-4,
            reverse_kl_mix=0.0,
            trainable_mode="router+norm",
            eos_token_id=0,
            device=torch.device("cpu"),
            label="guard",
        )
