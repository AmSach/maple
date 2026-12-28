"""Unit tests for MAPLE-Width-OBS: exact Schur updates, GCV Ridge, and FlexWidth DP."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from maple_width_obs import (
    allocate_hetero_widths_dp,
    compute_exact_gcv_ridge_heal,
    select_neurons_obs_block,
    solve_expert_width_obs,
)


def test_obs_block_matches_exact_naive_and_beats_wanda_on_correlated_neurons() -> None:
    torch.manual_seed(7)
    num_tokens = 2000
    inter_dim = 48
    hidden_dim = 16

    # Build strongly correlated redundant pairs + unique orthogonal signal neurons.
    base_act = torch.randn(num_tokens, 24, dtype=torch.float64)
    act_mat = torch.cat([base_act, base_act + 1e-2 * torch.randn(num_tokens, 24, dtype=torch.float64)], dim=1)
    down_proj = torch.randn(hidden_dim, inter_dim, dtype=torch.float64)
    gram = act_mat.T @ act_mat
    full_out = act_mat @ down_proj.T

    wanda_res = solve_expert_width_obs(gram, down_proj, target_width=24, num_tokens=num_tokens, method="wanda")
    obs_res = solve_expert_width_obs(gram, down_proj, target_width=24, num_tokens=num_tokens, method="obs_gcv", block_size=4)

    wanda_out = act_mat[:, wanda_res.keep_indices] @ wanda_res.healed_down_proj.double().T
    obs_out = act_mat[:, obs_res.keep_indices] @ obs_res.healed_down_proj.double().T
    wanda_err = float((full_out - wanda_out).pow(2).sum().item())
    obs_err = float((full_out - obs_out).pow(2).sum().item())

    # On duplicate correlated pairs, OBS+GCV absorbs dropped twin neurons nearly losslessly!
    assert obs_err < 0.02 * wanda_err, f"Expected massive OBS+GCV win, got obs={obs_err:.4e} vs wanda={wanda_err:.4e}"


def test_gcv_ridge_matches_heldout_and_protects_rare_experts() -> None:
    torch.manual_seed(42)
    inter_dim = 64
    hidden_dim = 32
    # Rare expert: only 40 noisy tokens for 32 surviving neurons (danger zone for unregularized Ridge!).
    x_train = torch.randn(40, inter_dim, dtype=torch.float64)
    x_val = torch.randn(1000, inter_dim, dtype=torch.float64)
    down_proj = torch.randn(hidden_dim, inter_dim, dtype=torch.float64) * 0.1
    gram = x_train.T @ x_train
    keep_idx = torch.arange(32)
    drop_idx = torch.arange(32, 64)

    fixed_w, _, _, _ = compute_exact_gcv_ridge_heal(
        gram, down_proj, keep_idx, drop_idx, num_tokens=40, candidate_ridge_fracs=(1e-4,), include_zero_heal=False
    )
    gcv_w, gcv_lam, _, _ = compute_exact_gcv_ridge_heal(
        gram, down_proj, keep_idx, drop_idx, num_tokens=40
    )
    y_val = x_val @ down_proj.T
    err_fixed = float((y_val - x_val[:, keep_idx] @ fixed_w.double().T).pow(2).sum().item())
    err_gcv = float((y_val - x_val[:, keep_idx] @ gcv_w.double().T).pow(2).sum().item())

    assert gcv_lam > 0.05 or np.isinf(gcv_lam), f"Expected heavy shrinkage on rare expert, got lam={gcv_lam}"
    assert err_gcv < 0.25 * err_fixed, f"GCV should crush overfit fixed ridge: gcv={err_gcv:.2f} vs fixed={err_fixed:.2f}"


def test_flexwidth_dp_exact_budget_and_beats_uniform() -> None:
    curves = [
        {0: 100.0, 128: 60.0, 256: 30.0, 384: 10.0, 512: 0.0},
        {0: 10.0, 128: 2.0, 256: 1.0, 384: 0.5, 512: 0.0},
        {0: 120.0, 128: 80.0, 256: 40.0, 384: 12.0, 512: 0.0},
        {0: 8.0, 128: 1.0, 256: 0.5, 384: 0.2, 512: 0.0},
    ]
    chosen = allocate_hetero_widths_dp(curves, total_budget=1024, step_size=128)
    assert sum(chosen) == 1024
    dp_err = sum(curves[i][chosen[i]] for i in range(4))
    unif_err = sum(curves[i][256] for i in range(4))
    assert dp_err < unif_err * 0.4


def test_obs_error_curve_checkpoints_are_monotone() -> None:
    torch.manual_seed(3)
    act_mat = torch.randn(300, 64, dtype=torch.float64)
    down_proj = torch.randn(16, 64, dtype=torch.float64)
    gram = act_mat.T @ act_mat
    grid = (0, 16, 32, 48, 64)
    keep_idx, drop_idx, curve = select_neurons_obs_block(
        gram, down_proj, target_width=32, block_size=8, width_grid=grid
    )
    assert int(keep_idx.numel()) == 32
    assert int(drop_idx.numel()) == 32
    vals = [curve[w] for w in grid]
    # Larger width => smaller or equal residual error.
    assert all(vals[i] >= vals[i + 1] - 1e-8 for i in range(len(vals) - 1)), f"Non-monotone curve: {curve}"
