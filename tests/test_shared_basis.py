"""Unit tests for MAPLE-SharedBasis and Cholesky-whitened SVD-LLM compression."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from maple_shared_basis import (
    choose_asymmetric_layer_ranks,
    compress_matrix_svd_llm,
    compute_exact_global_shared_basis_ranks,
    compute_shared_basis_from_covs,
    compute_shared_basis_layer_params,
)


def test_shared_basis_recovers_exact_low_rank_stream_at_50pct_params() -> None:
    torch.manual_seed(5)
    hidden_dim = 64
    true_rank = 24
    # Inputs and outputs lie inside exact 24-dim subspaces of R^64.
    u_true_in, _ = torch.linalg.qr(torch.randn(hidden_dim, true_rank, dtype=torch.float64))
    u_true_out, _ = torch.linalg.qr(torch.randn(hidden_dim, true_rank, dtype=torch.float64))
    x_mat = torch.randn(512, true_rank, dtype=torch.float64) @ u_true_in.T
    y_mat = torch.randn(512, true_rank, dtype=torch.float64) @ u_true_out.T

    res = compute_shared_basis_from_covs(x_mat.T @ x_mat, y_mat.T @ y_mat, rank_in=24, rank_out=24)
    assert res.captured_in_var > 0.999999
    assert res.captured_out_var > 0.999999

    x_rec = (x_mat.float() @ res.basis_in) @ res.basis_in.T
    y_rec = (y_mat.float() @ res.basis_out) @ res.basis_out.T
    assert float((x_mat.float() - x_rec).norm()) < 1e-3
    assert float((y_mat.float() - y_rec).norm()) < 1e-3


def test_asymmetric_ranks_respect_exact_50pct_param_budget() -> None:
    num_e, inter, hidden = 64, 1024, 2048
    orig = num_e * 3 * inter * hidden
    budget = orig // 2
    # Input decays much faster than output -> solver must spend more rank on output!
    ev_in = torch.exp(-torch.arange(hidden, dtype=torch.float64) / 200.0).numpy()
    ev_out = torch.exp(-torch.arange(hidden, dtype=torch.float64) / 900.0).numpy()
    r_in, r_out = choose_asymmetric_layer_ranks(ev_in, ev_out, num_e, inter, hidden, budget, step_size=32, min_rank=128)
    assert compute_shared_basis_layer_params(num_e, inter, hidden, r_in, r_out) <= budget
    assert r_out > r_in, f"Expected higher output rank when input decays faster: {(r_in, r_out)}"

    global_pairs = compute_exact_global_shared_basis_ranks(
        [(ev_in, ev_out, 1.0), (ev_in, ev_out, 0.2)],
        num_e, inter, hidden, 2 * budget, step_size=64, min_rank=256,
    )
    tot_used = sum(compute_shared_basis_layer_params(num_e, inter, hidden, ri, ro) for ri, ro in global_pairs)
    assert tot_used <= 2 * budget
    assert sum(global_pairs[0]) > sum(global_pairs[1])


def test_svd_llm_beats_plain_svd_under_anisotropic_inputs() -> None:
    torch.manual_seed(13)
    in_dim, out_dim, rank = 48, 32, 8
    # Strongly anisotropic input covariance: first 8 dims carry 100x energy.
    scales = torch.cat([torch.full((8,), 10.0), torch.full((40,), 0.2)]).double()
    x_mat = torch.randn(600, in_dim, dtype=torch.float64) * scales
    w_mat = torch.randn(out_dim, in_dim, dtype=torch.float64)
    w_mat[:, 8:] *= 2.0  # larger raw weight norm in low-energy dims fools plain SVD!

    u_llm, v_llm = compress_matrix_svd_llm(w_mat, x_mat.T @ x_mat, rank=rank, damp_frac=1e-4)
    u_s, s_s, vh_s = torch.linalg.svd(w_mat, full_matrices=False)
    w_plain = (u_s[:, :rank] * s_s[:rank]) @ vh_s[:rank, :]
    w_llm = (u_llm @ v_llm).double()

    y_true = x_mat @ w_mat.T
    err_plain = float((y_true - x_mat @ w_plain.T).pow(2).sum().item())
    err_llm = float((y_true - x_mat @ w_llm.T).pow(2).sum().item())
    assert err_llm < 0.05 * err_plain, f"SVD-LLM should crush plain SVD: llm={err_llm:.2f} vs plain={err_plain:.2f}"
