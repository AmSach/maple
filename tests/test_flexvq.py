"""Unit tests for `maple_flexvq.py`: exact byte budget, zero drops, hub-robust allocation, and layer apply."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from maple_flexvq import FLEXVQ_SAFE_STATES, apply_maple_flexvq_layer, solve_flexvq_allocation


def test_flexvq_allocation_respects_budget_and_keeps_all_experts() -> None:
    rng = np.random.default_rng(42)
    curves = np.zeros((32, 3), dtype=np.float64)
    for idx in range(32):
        base = rng.uniform(0.05, 1.0)
        curves[idx] = [base, base * 0.25, base * 0.06]
    # Inject a super-hub expert in layer 0.
    curves[0] = [50.0, 12.5, 3.0]

    plan, summary = solve_flexvq_allocation(
        curves, budget_bpw_total=3.00, num_layers=2, experts_per_layer=16, hub_robust=True
    )
    assert len(plan) == 32
    assert summary["kept_expert_pct"] == 100.0
    assert summary["realized_bpw"] <= 3.00 + 1e-3
    assert summary.get("count_vq4d_256", 0.0) > 0.0
    assert summary.get("count_vq2d_64", 0.0) > 0.0


def test_flexvq_allocation_on_real_cached_olmoe_curves() -> None:
    cache = Path(__file__).resolve().parents[1] / "logs" / "olmoe_10x" / "curves_dense.npz"
    if not cache.exists():
        return
    arr = np.load(cache)["curves"][:, 1:4]
    for budget in (2.75, 3.00, 3.55):
        plan, summary = solve_flexvq_allocation(arr, budget_bpw_total=budget, num_layers=16, experts_per_layer=64)
        print(f"REAL_FLEXVQ budget={budget:.2f}: {summary}")
        assert len(plan) == 1024
        assert summary["realized_bpw"] <= budget + 1e-3
        assert summary["kept_expert_pct"] == 100.0


def test_apply_maple_flexvq_layer_finite_outputs() -> None:
    torch.manual_seed(9)
    num_e, d_model, d_ff = 4, 64, 32
    experts = SimpleNamespace(
        gate_up_proj=nn.Parameter(torch.randn(num_e, 2 * d_ff, d_model) * 0.05),
        down_proj=nn.Parameter(torch.randn(num_e, d_model, d_ff) * 0.05),
    )
    gate = nn.Linear(d_model, num_e, bias=False)
    layer = SimpleNamespace(mlp=SimpleNamespace(experts=experts, gate=gate))
    inputs = [torch.randn(2, 16, d_model) for _ in range(2)]
    info = apply_maple_flexvq_layer(
        layer,
        inputs,
        state_indices=[0, 1, 2, 1],
        top_k=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
        states=FLEXVQ_SAFE_STATES,
    )
    expected_bpw = round((2.25 + 3.25 + 4.3125 + 3.25) / 4.0, 4)
    assert info["layer_bpw"] == expected_bpw
    assert torch.isfinite(experts.gate_up_proj).all()
    assert torch.isfinite(experts.down_proj).all()
