"""Unit tests for zero-training closed-form sequential MoE compensation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ENGINE_DIR = Path(__file__).resolve().parent.parent / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from maple_seq_compensate import (
    SequentialCompConfig,
    find_dropped_expert_twins,
    solve_down_proj_gauss_seidel_updates,
    solve_post_deletion_alpha_scales,
)


def test_alpha_scale_compensation_recovers_missing_signal_scale() -> None:
    torch.manual_seed(0)
    num_tokens, num_kept, hidden = 64, 4, 16
    expert_outputs = torch.randn(num_tokens, num_kept, hidden)
    true_scales = torch.tensor([1.2, 0.85, 1.35, 0.9])
    target_outputs = (expert_outputs * true_scales[None, :, None]).sum(dim=1)

    flat_out = expert_outputs.permute(1, 0, 2)  # [K, N, D]
    post_gram = torch.einsum("knd,jnd->kj", flat_out, flat_out)
    cross_target = torch.einsum("knd,nd->k", flat_out, target_outputs)

    cfg = SequentialCompConfig(alpha_ridge_frac=1e-4, alpha_min=0.5, alpha_max=1.8)
    alpha = solve_post_deletion_alpha_scales(post_gram, cross_target, cfg)
    assert torch.allclose(alpha, true_scales, atol=1e-2)


def test_gauss_seidel_down_proj_strictly_reduces_coupled_residual() -> None:
    torch.manual_seed(1)
    num_tokens, num_kept, hidden, inter = 200, 6, 32, 16
    top_k = 2
    base_weights = torch.randn(num_kept, hidden, inter) * 0.1
    true_deltas = torch.randn(num_kept, hidden, inter) * 0.02

    z_by_expert = []
    idx_by_expert = []
    # Assign each token to exactly 2 distinct surviving experts.
    assignments = torch.stack([torch.arange(num_tokens) % num_kept, (torch.arange(num_tokens) + 1) % num_kept], dim=1)
    residuals = torch.zeros(num_tokens, hidden)
    for eid in range(num_kept):
        tok_idx = torch.where((assignments == eid).any(dim=1))[0]
        z_e = torch.randn(tok_idx.shape[0], inter)
        z_by_expert.append(z_e)
        idx_by_expert.append(tok_idx)
        residuals[tok_idx] += z_e @ true_deltas[eid].T

    cfg = SequentialCompConfig(matrix_ridge_frac=0.01, damping=0.75, num_sweeps=2, min_tokens_per_expert=8)
    updated_w, stats = solve_down_proj_gauss_seidel_updates(base_weights, z_by_expert, idx_by_expert, residuals, cfg)

    # Recompute exact residual from updated weights independently.
    rebuilt = torch.zeros(num_tokens, hidden)
    for eid in range(num_kept):
        tok_idx = idx_by_expert[eid]
        rebuilt[tok_idx] += z_by_expert[eid] @ (updated_w[eid] - base_weights[eid]).T
    final_err = (residuals - rebuilt).pow(2).sum().item()
    init_err = residuals.pow(2).sum().item()

    assert stats["residual_reduction_pct"] > 70.0
    assert final_err < init_err * 0.3
    assert top_k == 2


def test_find_dropped_expert_twins_selects_highest_cosine_match() -> None:
    vecs = np.array(
        [
            [1.0, 0.0, 0.0],   # 0 kept
            [0.0, 1.0, 0.0],   # 1 kept
            [0.95, 0.05, 0.0], # 2 dropped -> twin 0
            [0.1, 0.99, 0.0],  # 3 dropped -> twin 1
        ],
        dtype=np.float64,
    )
    gram = vecs @ vecs.T
    twins = find_dropped_expert_twins(gram, keep_indices=[0, 1])
    assert twins == {2: 0, 3: 1}
