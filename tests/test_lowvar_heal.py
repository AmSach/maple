"""Unit tests for MAPLE-DiagScale and 2-fold Cross-Sequence CV Ridge."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from maple_lowvar_heal import fit_down_proj_cross_seq_cv_ridge, fit_per_neuron_diag_scale


def test_diag_scale_recovers_twin_drop_with_512x_fewer_params() -> None:
    torch.manual_seed(9)
    base = torch.randn(500, 16, dtype=torch.float64)
    act = torch.cat([base, base], dim=1)
    w_down = torch.randn(12, 32, dtype=torch.float64)
    # Give twin neuron identical direction so doubling survivor restores EXACT output!
    w_down[:, 16:] = w_down[:, :16]
    gram = act.T @ act
    keep = torch.arange(16)

    scaled_w, mean_s, rel_mse = fit_per_neuron_diag_scale(gram, w_down, keep, ridge_frac=1e-4)
    assert 1.95 <= mean_s <= 2.05, f"Expected scale ~2.0, got {mean_s}"
    assert rel_mse < 1e-4, f"Expected near-exact reconstruction, got {rel_mse}"
    assert scaled_w.shape == (12, 16)


def test_cross_seq_cv_blocks_correlated_overfit() -> None:
    torch.manual_seed(17)
    # Two uncorrelated noisy sequence folds with high-dim noise -> CV must shrink heavily or stay zero!
    a0 = torch.randn(48, 64, dtype=torch.float64)
    a1 = torch.randn(48, 64, dtype=torch.float64)
    w_down = torch.randn(16, 64, dtype=torch.float64) * 0.1
    keep = torch.arange(32)
    drop = torch.arange(32, 64)

    _healed, chosen_frac, oof_ratio = fit_down_proj_cross_seq_cv_ridge(a0.T @ a0, a1.T @ a1, w_down, keep, drop)
    assert oof_ratio <= 1.0 + 1e-9
    assert chosen_frac >= 0.3, f"Expected conservative CV lambda on uncorrelated noisy folds, got {chosen_frac}"
