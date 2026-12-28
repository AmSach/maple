"""Unit tests for MAPLE-OutBasis budget solvers and MAPLE-Sparse24 (`2:4` & SparseGPT)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from maple_out_basis import (
    choose_max_kept_experts_for_out_basis,
    choose_max_width_for_out_basis,
    compute_out_basis_params,
    fit_orthonormal_output_basis,
    solve_layer_out_basis_budget_dp,
)
from maple_sparse24 import apply_sparsegpt_cholesky, apply_sparsegpt_cholesky_batched, apply_wanda_magnitude_mask


def test_out_basis_budget_and_orthonormal_fit() -> None:
    orig = 64 * 3 * 1024 * 2048
    k_512 = choose_max_kept_experts_for_out_basis(64, 1024, 2048, 512, orig // 2)
    assert k_512 == 42
    assert compute_out_basis_params(k_512, 1024, 2048, 512) <= orig // 2
    w_64 = choose_max_width_for_out_basis(64, 2048, 512, orig // 2, align=16)
    assert w_64 >= 608
    assert compute_out_basis_params(64, w_64, 2048, 512) <= orig // 2

    torch.manual_seed(5)
    y = torch.randn(500, 32, dtype=torch.float64)
    # Give high variance along first 8 dims.
    y[:, :8] *= 10.0
    v_out, cap = fit_orthonormal_output_basis(y.T @ y, rank_out=8)
    assert v_out.shape == (32, 8)
    assert cap > 0.95
    assert torch.allclose(v_out.T @ v_out, torch.eye(8), atol=1e-4)

    eigs = [np.linspace(10.0, 0.1, 2048) for _ in range(4)]
    ranks = solve_layer_out_basis_budget_dp(eigs, [1.5, 1.2, 0.8, 0.5], 40, 1024, 2048, 4 * (orig // 2))
    assert ranks[0] >= ranks[-1]


def test_sparsegpt_24_exact_pattern_and_beats_wanda() -> None:
    torch.manual_seed(7)
    n_tok, in_dim, out_dim = 512, 64, 32
    base = torch.randn(n_tok, in_dim // 2)
    # Correlated adjacent pairs make OBS error compensation crush naive Wanda!
    x = torch.stack([base, base + 0.05 * torch.randn_like(base)], dim=-1).reshape(n_tok, in_dim)
    w = torch.randn(out_dim, in_dim)
    h = x.T @ x
    y_true = x @ w.T

    w_wanda = apply_wanda_magnitude_mask(w, h.diagonal(), n_m_pattern=(2, 4))
    w_sgpt = apply_sparsegpt_cholesky(w, h, n_m_pattern=(2, 4), block_size=32, damp_frac=1e-3)

    # Verify exact 2:4 sparsity pattern (every 4-element group has >= 2 exact zeros).
    assert (w_sgpt.view(out_dim, in_dim // 4, 4) == 0).sum(dim=-1).min().item() >= 2
    assert (w_wanda.view(out_dim, in_dim // 4, 4) == 0).sum(dim=-1).min().item() >= 2

    err_wanda = float((y_true - x @ w_wanda.T).pow(2).sum().item())
    err_sgpt = float((y_true - x @ w_sgpt.T).pow(2).sum().item())
    assert err_sgpt < 0.25 * err_wanda, f"SparseGPT should crush Wanda: sgpt={err_sgpt:.2f} vs wanda={err_wanda:.2f}"


def test_sparsegpt_batched_matches_single_exact() -> None:
    torch.manual_seed(19)
    ws = torch.randn(3, 24, 32)
    xs = torch.randn(3, 128, 32)
    hs = torch.bmm(xs.transpose(1, 2), xs)
    batched_out = apply_sparsegpt_cholesky_batched(ws, hs, sparsity=0.5, n_m_pattern=(2, 4), block_size=16, damp_frac=1e-2)
    for b_idx in range(3):
        ref = apply_sparsegpt_cholesky(ws[b_idx], hs[b_idx], sparsity=0.5, n_m_pattern=(2, 4), block_size=16, damp_frac=1e-2)
        assert torch.allclose(batched_out[b_idx], ref, atol=1e-4, rtol=1e-4)

