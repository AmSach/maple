"""Unit tests for MAPLE-FN RMSNorm perturbation Gram and closed-form Tilted-Novice RRR."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ENGINE_DIR = Path(__file__).resolve().parent.parent / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from maple_fn_novice import (
    compute_fn_finite_rmsnorm_diff_sq,
    fit_tilted_novice_rrr,
    project_through_rmsnorm_jacobian,
    solve_fn_independent_keep,
)


def _rmsnorm(x: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return gamma * x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def test_fn_finite_rmsnorm_diff_matches_direct_difference() -> None:
    torch.manual_seed(0)
    residual = torch.randn(16, 64) * 3.0
    contrib = torch.randn(16, 64) * 0.4
    gamma = torch.rand(64) + 0.5

    formula_sq = compute_fn_finite_rmsnorm_diff_sq(residual, contrib, gamma, eps=1e-5)
    direct_sq = (_rmsnorm(residual, gamma) - _rmsnorm(residual - contrib, gamma)).pow(2).sum(dim=-1)
    assert torch.allclose(formula_sq, direct_sq, rtol=1e-4, atol=1e-5)


def test_rmsnorm_jacobian_suppresses_radial_expert_and_preserves_orthogonal_expert() -> None:
    residual = torch.tensor([[10.0, 0.0, 0.0, 0.0]])
    gamma = torch.ones(4)
    # Expert 0 has norm 5.0 PURELY radial along residual; Expert 1 has norm 1.0 orthogonal.
    radial_vec = torch.tensor([5.0, 0.0, 0.0, 0.0])
    ortho_vec = torch.tensor([0.0, 1.0, 0.0, 0.0])
    vecs = torch.stack([radial_vec, ortho_vec], dim=0).unsqueeze(0)  # [1, 2, 4]

    projected = project_through_rmsnorm_jacobian(residual, vecs, gamma, eps=1e-8)
    radial_score = float(projected[0, 0].pow(2).sum().item())
    ortho_score = float(projected[0, 1].pow(2).sum().item())
    assert radial_score < 1e-6
    assert ortho_score > 0.03
    assert solve_fn_independent_keep(np.array([radial_score, ortho_score]), target_experts=1) == [1]


def test_tilted_novice_rrr_recovers_low_rank_operator_out_of_sample() -> None:
    torch.manual_seed(42)
    num_train, num_test, hidden, true_rank = 600, 200, 32, 6
    true_a = torch.randn(hidden, true_rank) * 0.4
    true_b = torch.randn(true_rank, hidden) * 0.4
    true_bias = torch.randn(hidden) * 0.5

    x_all = torch.randn(num_train + num_test, hidden)
    w_all = torch.rand(num_train + num_test) * 0.5 + 0.1
    m_cond_all = true_bias + (x_all @ true_a) @ true_b + torch.randn(num_train + num_test, hidden) * 0.05
    m_all = m_cond_all * w_all.unsqueeze(-1)

    op_mean = fit_tilted_novice_rrr(
        x_all[:num_train], m_all[:num_train], drop_mass=w_all[:num_train], rank=0, use_drop_mass_gate=True
    )
    op_r6 = fit_tilted_novice_rrr(
        x_all[:num_train], m_all[:num_train], drop_mass=w_all[:num_train], rank=6, ridge_frac=0.01, use_drop_mass_gate=True
    )

    pred_mean = op_mean.apply(x_all[num_train:], drop_mass=w_all[num_train:])
    pred_r6 = op_r6.apply(x_all[num_train:], drop_mass=w_all[num_train:])
    true_test = m_all[num_train:]

    mse_mean = float((pred_mean - true_test).pow(2).mean().item())
    mse_r6 = float((pred_r6 - true_test).pow(2).mean().item())
    assert mse_r6 < mse_mean * 0.05
    assert op_r6.num_parameters() < 32 * 32
