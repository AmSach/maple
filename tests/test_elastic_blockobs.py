"""CPU unit tests for `maple_elastic_blockobs.py`."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from maple_elastic_blockobs import (
    apply_elastic_blockobs_layer,
    compute_expert_elastic_bpw,
    solve_elastic_blockobs_allocation,
)


class _DummyExpert(nn.Module):
    def __init__(self, h: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(h, inter, bias=False)
        self.up_proj = nn.Linear(h, inter, bias=False)
        self.down_proj = nn.Linear(inter, h, bias=False)


class _DummyLayer(nn.Module):
    def __init__(self, n_exp: int = 4, h: int = 64, inter: int = 64) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(h, n_exp, bias=False)
        self.mlp.experts = nn.ModuleList([_DummyExpert(h, inter) for _ in range(n_exp)])


def test_elastic_knapsack_respects_bpw_budget() -> None:
    scores = [0.1, 0.4, 0.8, 1.5]
    chosen, realized_bpw = solve_elastic_blockobs_allocation(
        scores, budget_bpw_total=3.0, weight_bits=4, quant_group_size=64
    )
    assert len(chosen) == 4
    assert realized_bpw <= 3.0 + 1e-6
    assert chosen[-1] >= chosen[0]
    assert compute_expert_elastic_bpw(0, 16, 4, 64) == 0.0


def test_apply_elastic_blockobs_layer_int4_runs_cleanly() -> None:
    torch.manual_seed(0)
    layer = _DummyLayer(n_exp=4, h=64, inter=64)
    inputs = [torch.randn(16, 64)]
    mse_zero, mse_post = apply_elastic_blockobs_layer(
        layer,
        inputs,
        num_experts=4,
        top_k=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
        keep_n_per_expert=[0, 5, 7, 16],
        weight_bits=4,
        quant_group_size=64,
    )
    assert mse_post < mse_zero
    assert torch.all(layer.mlp.experts[0].down_proj.weight == 0)
