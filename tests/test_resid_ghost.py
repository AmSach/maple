"""Unit tests for MAPLE-Resid linear-predictability pruning and cluster-routed Ghost Bank."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ENGINE_DIR = Path(__file__).resolve().parent.parent / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from maple_resid_ghost import (
    build_predictability_adjusted_gram,
    compute_linear_predictability_scores,
    fit_ghost_bank,
)
from maple_v2_solver import LayerProfileStats, solve_layer_pruning


def test_predictability_adjusted_gram_drops_loud_linear_expert_and_keeps_nonlinear_specialist() -> None:
    torch.manual_seed(0)
    num_tokens, hidden = 400, 16
    x = torch.randn(num_tokens, hidden)
    true_w = torch.randn(hidden, hidden) * 0.6

    # Expert 0: LOUD pure linear map (R^2 ~ 1.0 -> Ghost Bank replaces it almost losslessly!)
    y_linear_loud = 2.0 * (x @ true_w)
    # Expert 1: Quiet PURELY nonlinear map (quadratic/sinusoid -> impossible for linear proxy!)
    y_nonlinear = torch.sin(x * 2.5) * 0.9

    total_e, unexp_e, cv_r2 = compute_linear_predictability_scores(
        [x, x], [y_linear_loud, y_nonlinear], ridge_frac=0.05, min_tokens=16
    )
    assert cv_r2[0] > 0.90
    assert cv_r2[1] < 0.25

    # Raw Gram favors loud linear expert 0; predictability-adjusted Gram flips to keep nonlinear expert 1!
    stacked = torch.stack([y_linear_loud, y_nonlinear], dim=0)  # [2, N, D]
    raw_gram = torch.einsum("end,jnd->ej", stacked, stacked).numpy()
    assert raw_gram[0, 0] > raw_gram[1, 1]

    adj_gram = build_predictability_adjusted_gram(raw_gram, total_e, unexp_e)
    stats_adj = LayerProfileStats(
        layer_idx=0, num_passes=1, num_experts=2,
        gram=adj_gram[None], counts=np.array([[num_tokens, num_tokens]], dtype=np.float64),
        gate_sum=np.ones((1, 2)), reap_mass=np.ones((1, 2)),
        target_energy=np.array([float(np.sum(adj_gram))]),
    )
    res = solve_layer_pruning(stats_adj, target_experts=1, method="maple_v2_gram", normalize_passes=False)
    assert res.keep_indices == [1]


def test_cluster_routed_ghost_bank_beats_single_global_linear_on_two_orthogonal_domains() -> None:
    torch.manual_seed(7)
    num_tokens, hidden = 600, 24
    x = torch.randn(num_tokens, hidden)
    w_code = torch.randn(hidden, hidden) * 0.5
    w_prose = -w_code  # Opposite linear maps! Single global map averages them straight to ~0!

    half = num_tokens // 2
    idx_e0 = torch.arange(0, half)
    idx_e1 = torch.arange(half, num_tokens)
    w_tok = torch.full((half,), 0.4)
    c_e0 = (x[idx_e0] @ w_code) * 0.4
    c_e1 = (x[idx_e1] @ w_prose) * 0.4

    # Give experts orthogonal Gram entries so clustering separates {0} and {1}.
    gram = np.array([[100.0, 0.0], [0.0, 100.0]], dtype=np.float64)
    contribs = {0: (idx_e0, w_tok, c_e0), 1: (idx_e1, w_tok, c_e1)}

    bank_c1 = fit_ghost_bank(x, contribs, gram, dropped_indices=[0, 1], num_experts_orig=2, num_clusters=1, rank_per_cluster=16)
    bank_c2 = fit_ghost_bank(x, contribs, gram, dropped_indices=[0, 1], num_experts_orig=2, num_clusters=2, rank_per_cluster=16)

    top_idx = torch.cat([torch.zeros(half, 1, dtype=torch.long), torch.ones(half, 1, dtype=torch.long)], dim=0)
    top_w = torch.full((num_tokens, 1), 0.4)
    target = torch.cat([c_e0, c_e1], dim=0)

    err_c1 = float((bank_c1.apply(x, top_idx, top_w) - target).pow(2).mean().item())
    err_c2 = float((bank_c2.apply(x, top_idx, top_w) - target).pow(2).mean().item())
    assert err_c2 < err_c1 * 0.15
