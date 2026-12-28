"""Unit tests for MAPLE-GateLS closed-form optimal gating and router delta Ridge."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from maple_gatels import compute_router_delta_ridge, solve_token_optimal_gate_weights


def test_token_optimal_gate_weights_slashed_reconstruction_error() -> None:
    torch.manual_seed(3)
    num_t, top_k, dim = 64, 8, 32
    expert_out = torch.randn(num_t, top_k, dim)
    true_w = torch.rand(num_t, top_k) * 0.4
    target = torch.bmm(true_w.unsqueeze(1), expert_out).squeeze(1)
    # Distorted post-pruning frozen weights (~1.8x inflated / noisy).
    init_w = torch.clamp(true_w * 1.6 + 0.05 * torch.randn(num_t, top_k), min=0.0)

    w_opt = solve_token_optimal_gate_weights(expert_out, target, init_w, ridge_frac=1e-4, min_w=0.0, max_w=1.5)
    err_init = float((target - torch.bmm(init_w.unsqueeze(1), expert_out).squeeze(1)).pow(2).sum().item())
    err_opt = float((target - torch.bmm(w_opt.unsqueeze(1), expert_out).squeeze(1)).pow(2).sum().item())
    assert err_opt < 0.01 * err_init, f"Expected massive GateLS error drop: opt={err_opt:.4f} vs init={err_init:.4f}"


def test_router_delta_ridge_recovers_exact_logit_shift() -> None:
    torch.manual_seed(11)
    n_tok, hidden, kept = 1000, 16, 8
    x = torch.randn(n_tok, hidden, dtype=torch.float64)
    true_dw = torch.randn(kept, hidden, dtype=torch.float64) * 0.2
    dz = x @ true_dw.T
    est_dw = compute_router_delta_ridge(x.T @ x, x.T @ dz, ridge_frac=1e-4)
    assert torch.allclose(est_dw.double(), true_dw, atol=1e-3)
