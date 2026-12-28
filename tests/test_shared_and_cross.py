"""Unit tests for MAPLE Wave 2: SwiGLU Harvesting, Shared Core GCV, and Cross-Expert Refinement."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from maple_shared_and_cross import (
    apply_cross_expert_gauss_seidel_step,
    fit_harvested_swiglu_down_proj_gcv,
    rank_and_harvest_swiglu_neurons,
)


class _DummyExperts(nn.Module):
    def __init__(self, num_experts: int, hidden_dim: int, inter_dim: int) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter_dim, hidden_dim) * 0.2)
        self.down_proj = nn.Parameter(torch.randn(num_experts, hidden_dim, inter_dim) * 0.2)
        self.act_fn = F.silu

    def forward(self, hidden_flat: torch.Tensor, top_indices: torch.Tensor, top_weights: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(hidden_flat)
        num_e = self.gate_up_proj.shape[0]
        for eid in range(num_e):
            mask = top_indices == eid
            if not mask.any():
                continue
            tp, kp = torch.where(mask)
            gu = F.linear(hidden_flat[tp], self.gate_up_proj[eid])
            g, u = gu.chunk(2, dim=-1)
            y = F.linear(self.act_fn(g) * u, self.down_proj[eid]) * top_weights[tp, kp, None]
            out.index_add_(0, tp, y)
        return out


class _DummyMoe(nn.Module):
    def __init__(self, num_experts: int, hidden_dim: int, inter_dim: int, top_k: int) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden_dim, num_experts, bias=False)
        self.experts = _DummyExperts(num_experts, hidden_dim, inter_dim)
        self.top_k = top_k

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        b, s, d = hidden_states.shape
        x = hidden_states.reshape(-1, d)
        probs = torch.softmax(self.gate(x), dim=-1)
        tw, ti = torch.topk(probs, k=self.top_k, dim=-1, sorted=False)
        return self.experts(x, ti, tw).reshape(b, s, d)


class _DummyLayer(nn.Module):
    def __init__(self, num_experts: int, hidden_dim: int, inter_dim: int, top_k: int) -> None:
        super().__init__()
        self.mlp = _DummyMoe(num_experts, hidden_dim, inter_dim, top_k)


def test_harvest_swiglu_respects_diversity_cap_and_fits_nonlinear_target() -> None:
    torch.manual_seed(11)
    experts = _DummyExperts(num_experts=4, hidden_dim=16, inter_dim=8)
    grams = [torch.eye(8, dtype=torch.float64) * (10.0 if e == 0 else 1.0) for e in range(4)]

    picked, gu_out, dn_out = rank_and_harvest_swiglu_neurons(
        experts, [0, 1, 2, 3], grams, num_harvest=8, device=torch.device("cpu"), dtype=torch.float32,
        diversity_per_expert_cap=2,
    )
    assert len(picked) == 8
    assert gu_out.shape == (16, 16)
    assert dn_out.shape == (16, 8)
    # Cap=2 ensures every expert contributes exactly 2 neurons instead of expert 0 taking all 8.
    assert len({e for e, _ in picked}) == 4

    inputs = [torch.randn(128, 16) for _ in range(4)]
    targets = []
    for x in inputs:
        g, u = F.linear(x, gu_out).chunk(2, dim=-1)
        targets.append(F.linear(F.silu(g) * u, dn_out))
    fitted_dn, _lam, rel_err = fit_harvested_swiglu_down_proj_gcv(
        gu_out, inputs, targets, device=torch.device("cpu"), dtype=torch.float32
    )
    assert rel_err < 1e-3, f"Expected near-exact SwiGLU reconstruction, got rel_err={rel_err}"
    assert torch.allclose(fitted_dn, dn_out, atol=1e-2)


def test_cross_expert_gauss_seidel_strictly_reduces_global_mse() -> None:
    torch.manual_seed(21)
    layer = _DummyLayer(num_experts=4, hidden_dim=16, inter_dim=8, top_k=2)
    inputs = [torch.randn(64, 16) for _ in range(4)]
    with torch.no_grad():
        targets = [layer.mlp(x.unsqueeze(0))[0] for x in inputs]
        # Perturb down_proj slightly to simulate post-pruning residual error.
        layer.mlp.experts.down_proj.mul_(0.7)

    stats = apply_cross_expert_gauss_seidel_step(
        layer, inputs, targets, num_experts=4, top_k=2, device=torch.device("cpu"), dtype=torch.float32
    )
    assert stats["updated_experts"] > 0
    assert stats["after_rel_mse"] < 0.7 * stats["before_rel_mse"], f"Expected strong MSE drop: {stats}"
