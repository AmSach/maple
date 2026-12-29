"""Unit tests for MAPLE-BlockOBS-7x7 intra-block refit and zero-byte RowRescale."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from maple_flexnm_kernel import pack_flexnm_matrix, unpack_flexnm_matrix
from maple_flexnm_plus import apply_block16_obs_refit, apply_row_energy_rescale
from maple_sparse24 import apply_wanda_magnitude_mask


def test_block16_obs_refit_preserves_exact_7_16_and_beats_wanda() -> None:
    torch.manual_seed(7)
    n_tok, in_dim, out_dim = 512, 64, 32
    # Strongly correlated 16-lane blocks make intra-block 7x7 Ridge refit shine!
    base = torch.randn(n_tok, in_dim // 2)
    x = torch.stack([base, base + 0.08 * torch.randn_like(base)], dim=-1).reshape(n_tok, in_dim)
    w = torch.randn(out_dim, in_dim)
    h = x.T @ x
    y_true = x @ w.T

    w_wanda = apply_wanda_magnitude_mask(w, h.diagonal(), n_m_pattern=(7, 16))
    w_plus = apply_block16_obs_refit(w, h, keep_n=7, ridge_frac=0.01, apply_row_rescale=True)

    # Exact 7:16 sparsity preserved (at least 9 zeros in every 16-weight block).
    zeros_per_block = (w_plus.view(out_dim, in_dim // 16, 16) == 0).sum(dim=-1)
    assert int(zeros_per_block.min().item()) >= 9

    # Packs losslessly into exact 50.000% FP16+uint16 bitmap bytes!
    packed = pack_flexnm_matrix(w_plus, keep_n=7)
    assert abs(packed.actual_byte_ratio() - 0.50) < 1e-9
    assert torch.equal(unpack_flexnm_matrix(packed), w_plus.to(torch.float16))

    err_wanda = float((y_true - x @ w_wanda.T).pow(2).sum().item())
    err_plus = float((y_true - x @ w_plus.T).pow(2).sum().item())
    assert err_plus < 0.25 * err_wanda, f"BlockOBS-7x7 should crush Wanda: plus={err_plus:.2f} vs wanda={err_wanda:.2f}"


def test_row_energy_rescale_cuts_shrinkage_error_zero_bytes() -> None:
    torch.manual_seed(13)
    x = torch.randn(256, 32)
    w_orig = torch.randn(16, 32)
    # Simulate uniform shrinkage from dropping weights.
    w_shrunk = w_orig * 0.85
    h = x.T @ x
    y_true = x @ w_orig.T
    w_rescaled = apply_row_energy_rescale(w_shrunk, w_orig, h, ridge_frac=1e-4)
    err_before = float((y_true - x @ w_shrunk.T).pow(2).sum().item())
    err_after = float((y_true - x @ w_rescaled.T).pow(2).sum().item())
    assert err_after < 0.01 * err_before
