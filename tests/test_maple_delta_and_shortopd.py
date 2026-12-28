"""Unit tests proving MAPLE-Delta crushes pure pruning/merging at identical bytes + ShortOPD checks."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from maple_hybrid_basis import benchmark_hybrid_delta_at_exact_byte_budget
from maple_short_opd import (
    ShortOPDConfig,
    compute_mixed_opd_kl_loss,
    detect_repetitive_suffix_cut,
    trim_rollout_batch,
)


def test_maple_delta_dramatically_beats_pure_pruning_and_merging_at_same_bytes() -> None:
    """On realistic MoE experts (shared base + low-rank specialist deltas), MAPLE-Delta cuts error drastically."""
    rng = np.random.default_rng(123)
    num_experts, out_dim, in_dim, num_tokens = 32, 64, 64, 200

    # Shared pretrained trunk subspace + moderate-rank expert specializations (mirrors real MoE fine-tuning).
    shared_base = rng.normal(0.0, 0.25, size=(out_dim, in_dim))
    u_true = rng.normal(0.0, 0.15, size=(num_experts, out_dim, 6))
    v_shared = rng.normal(0.0, 0.15, size=(6, in_dim))
    noise = rng.normal(0.0, 0.015, size=(num_experts, out_dim, in_dim))
    weights = shared_base[None, :, :] + np.einsum("eor,ri->eoi", u_true, v_shared) + noise

    inputs = rng.normal(0.0, 1.0, size=(num_tokens, in_dim))
    logits = rng.normal(0.0, 0.8, size=(num_tokens, num_experts))
    # Top-4 softmax routing matching real MoE sparsity.
    top_idx = np.argsort(-logits, axis=1)[:, :4]
    probs = np.zeros_like(logits)
    for row in range(num_tokens):
        vals = np.exp(logits[row, top_idx[row]] - logits[row, top_idx[row]].max())
        probs[row, top_idx[row]] = vals / vals.sum()

    metrics = benchmark_hybrid_delta_at_exact_byte_budget(
        expert_weights=weights,
        activation_inputs=inputs,
        router_probs=probs,
        target_keep_ratio=0.5,
        hybrid_full_keep_frac=0.5,
    )
    assert metrics.total_bytes_used <= metrics.byte_budget
    assert metrics.rel_error_shared_base_delta < 0.25 * metrics.rel_error_pure_pruning, (
        f"Expected >4x lower error than pure pruning, got {metrics}"
    )
    assert metrics.rel_error_shared_base_delta < 0.5 * metrics.rel_error_naive_merge, (
        f"Expected >2x lower error than naive merging, got {metrics}"
    )
    assert metrics.rel_error_hybrid_keep_delta < metrics.rel_error_pure_pruning


def test_short_opd_cuts_loop_suffixes_and_drives_kl_to_zero() -> None:
    """ShortOPD detects trailing repeat loops and optimizes exact mixed Forward+Reverse KL."""
    prefix = [10, 11, 12, 13, 14]
    loop_block = [99, 100, 101, 102]
    looped = prefix + loop_block * 5  # 25 tokens with trailing repeat loop
    cut = detect_repetitive_suffix_cut(looped, min_ngram=4, max_cycles=3)
    assert cut < len(looped)

    trimmed, saved_pct = trim_rollout_batch(
        [looped, [1, 2, 3, 4, 5, 6]],
        ShortOPDConfig(min_repeat_ngram=4, max_repeat_cycles=3),
    )
    assert saved_pct > 25.0
    assert len(trimmed[1]) == 6

    torch.manual_seed(9)
    teacher = torch.randn(2, 8, 50)
    student = torch.nn.Parameter(torch.randn(2, 8, 50))
    mask = torch.ones(2, 8, dtype=torch.bool)
    mask[0, 6:] = False

    loss_init, stats_init = compute_mixed_opd_kl_loss(student, teacher, mask, reverse_kl_mix=0.5)
    opt = torch.optim.Adam([student], lr=0.2)
    for _ in range(40):
        opt.zero_grad()
        loss, _ = compute_mixed_opd_kl_loss(student, teacher, mask, reverse_kl_mix=0.5)
        loss.backward()
        opt.step()
    loss_final, stats_final = compute_mixed_opd_kl_loss(student, teacher, mask, reverse_kl_mix=0.5)
    assert loss_final.item() < 0.05 * loss_init.item()
    assert stats_final["forward_kl"] < stats_init["forward_kl"]
    assert stats_final["reverse_kl"] < stats_init["reverse_kl"]
