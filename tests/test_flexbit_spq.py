"""CPU unit tests for `maple_flexbit_spq.py`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from maple_flexbit_spq import (
    FLEXBIT_DENSE_STATES,
    FLEXBIT_SAFE_STATES,
    SPQ_MIXED_STATES,
    FlexBitState,
    apply_flexbit_spq_layer,
    estimate_expert_flexbit_curves,
    normalize_hub_robust_curves,
    solve_flexbit_spq_allocation,
)


class _FusedExperts(nn.Module):
    def __init__(self, n_exp: int, hidden: int, inter: int) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(n_exp, 2 * inter, hidden) * 0.05)
        self.down_proj = nn.Parameter(torch.randn(n_exp, hidden, inter) * 0.05)


class _DummyFusedLayer(nn.Module):
    def __init__(self, n_exp: int = 4, hidden: int = 64, inter: int = 32) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(hidden, n_exp, bias=False)
        self.mlp.experts = _FusedExperts(n_exp, hidden, inter)


def test_exact_bpw_accounts_for_bitmap_scale_and_zp() -> None:
    st_dense_i4 = FlexBitState(16, 4, group_m=16, quant_group_size=64, asym=True)
    assert abs(st_dense_i4.exact_bpw() - (4.0 + 16.0 / 64.0 + 4.0 / 64.0)) < 1e-9

    st_sparse_7_16_i4 = FlexBitState(7, 4, group_m=16, quant_group_size=64, asym=True)
    expected = (7.0 / 16.0) * (4.0 + 16.0 / 64.0 + 4.0 / 64.0) + 1.0
    assert abs(st_sparse_7_16_i4.exact_bpw() - expected) < 1e-9

    st_fp8 = FlexBitState(16, 8, group_m=16, quant_group_size=64, asym=False, is_fp8=True)
    assert abs(st_fp8.exact_bpw() - 8.25) < 1e-9


def test_flexbit_and_spq_budget_allocation_and_layer_apply() -> None:
    torch.manual_seed(5)
    layer = _DummyFusedLayer(n_exp=4, hidden=64, inter=32)
    inputs = [torch.randn(48, 64)]

    curves = estimate_expert_flexbit_curves(
        layer, inputs, num_experts=4, top_k=2, device=torch.device("cpu"), states=SPQ_MIXED_STATES
    )
    assert curves.shape == (4, len(SPQ_MIXED_STATES))

    chosen, summary = solve_flexbit_spq_allocation(
        curves, states=SPQ_MIXED_STATES, budget_bpw_total=2.5, num_layers=1, experts_per_layer=4, min_kept_per_layer=2
    )
    assert len(chosen) == 4
    assert summary["realized_bpw"] <= 2.5 + 1e-4

    info = apply_flexbit_spq_layer(
        layer,
        inputs,
        state_indices=chosen,
        states=SPQ_MIXED_STATES,
        top_k=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert info["layer_bpw"] <= 2.5 + 1e-4

    # Check dense FLEXBIT state space allocates strictly inside budget.
    d_curves = np.array([[100.0, 20.0, 8.0, 2.0, 0.2], [10.0, 3.0, 1.0, 0.3, 0.05]])
    d_chosen, d_sum = solve_flexbit_spq_allocation(
        d_curves, states=FLEXBIT_DENSE_STATES, budget_bpw_total=3.0, num_layers=1, experts_per_layer=2, min_kept_per_layer=2
    )
    assert d_sum["realized_bpw"] <= 3.0 + 1e-4
    # Hot expert 0 must get equal or higher precision than cold expert 1.
    assert FLEXBIT_DENSE_STATES[d_chosen[0]].exact_bpw() >= FLEXBIT_DENSE_STATES[d_chosen[1]].exact_bpw()


def test_hub_robust_normalization_prevents_layer_starvation() -> None:
    # Layer 0 has one super-hub holding 97.1% of raw energy (matching real OLMoE L02).
    raw_curves = np.array(
        [
            [0.971, 0.30, 0.12, 0.04, 0.005],
            [0.010, 0.004, 0.0015, 0.0005, 0.00005],
            [0.010, 0.004, 0.0015, 0.0005, 0.00005],
            [0.009, 0.0036, 0.0013, 0.0004, 0.00004],
            [0.25, 0.10, 0.04, 0.012, 0.001],
            [0.25, 0.10, 0.04, 0.012, 0.001],
            [0.25, 0.10, 0.04, 0.012, 0.001],
            [0.25, 0.10, 0.04, 0.012, 0.001],
        ],
        dtype=np.float64,
    )
    rob = normalize_hub_robust_curves(raw_curves, num_layers=2, experts_per_layer=4)
    assert rob.shape == raw_curves.shape
    chosen, summary = solve_flexbit_spq_allocation(
        raw_curves,
        states=FLEXBIT_DENSE_STATES,
        budget_bpw_total=3.25,
        num_layers=2,
        experts_per_layer=4,
        min_kept_per_layer=4,
        hub_robust=True,
    )
    assert summary["kept_expert_pct"] == 100.0
    assert all(FLEXBIT_DENSE_STATES[idx].keep_n > 0 for idx in chosen)

    # Safe >=INT3 state space keeps every expert at INT3 or above.
    safe_curves = raw_curves[:, 2:]
    safe_chosen, safe_sum = solve_flexbit_spq_allocation(
        safe_curves,
        states=FLEXBIT_SAFE_STATES,
        budget_bpw_total=3.6,
        num_layers=2,
        experts_per_layer=4,
        min_kept_per_layer=4,
        hub_robust=True,
    )
    assert safe_sum["realized_bpw"] <= 3.6 + 1e-4
    assert all(FLEXBIT_SAFE_STATES[idx].weight_bits >= 3 for idx in safe_chosen)
