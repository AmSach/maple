"""CPU unit tests for `maple_dense_plus.py`."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from maple_dense_plus import (
    apply_maple_dense_plus_layer,
    solve_nonuniform_flexe_budget,
)


class _DummyExpert(nn.Module):
    def __init__(self, h: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(h, inter, bias=False)
        self.up_proj = nn.Linear(h, inter, bias=False)
        self.down_proj = nn.Linear(inter, h, bias=False)


class _DummyLayer(nn.Module):
    def __init__(self, n_exp: int = 6, h: int = 32, inter: int = 32) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(h, n_exp, bias=False)
        self.mlp.experts = nn.ModuleList([_DummyExpert(h, inter) for _ in range(n_exp)])


def test_nonuniform_flexe_budget_hits_exact_total() -> None:
    scores = [[10.0, 9.0, 8.0, 1.0], [2.0, 1.5, 0.5, 0.1]]
    kept = solve_nonuniform_flexe_budget(scores, target_total_kept=5, min_keep_per_layer=2)
    assert sum(kept) == 5
    assert kept[0] == 3
    assert kept[1] == 2


def test_apply_maple_dense_plus_layer_reduces_mse() -> None:
    torch.manual_seed(7)
    layer = _DummyLayer(n_exp=6, h=32, inter=32)
    inputs = [torch.randn(24, 32)]
    pre_mse, post_mse = apply_maple_dense_plus_layer(
        layer,
        inputs,
        keep_indices=[0, 1, 2, 3],
        top_k=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert len(layer.mlp.experts) == 4
    assert layer.mlp.gate.weight.shape[0] == 4
    assert post_mse <= pre_mse
