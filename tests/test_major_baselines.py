"""Unit tests for all major MoE pruning/merging baselines (`M-SMoE`, `HC-SMoE`, `DiEP`, guard merge)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ENGINE_DIR = Path(__file__).resolve().parent.parent / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from maple_major_baselines import build_hcsmoe_clusters, build_msmoe_clusters


def test_msmoe_and_hcsmoe_cluster_invariants() -> None:
    """Verify M-SMoE and HC-SMoE partition all experts cleanly into exact keep_k clusters."""
    rng = np.random.default_rng(42)
    # Four tight pairs of experts so HC-SMoE groups true twins cleanly!
    centers = rng.normal(size=(4, 16))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    vecs = np.vstack([centers[i // 2] + 0.02 * rng.normal(size=16) for i in range(8)])
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    counts = np.array([100.0, 20.0, 90.0, 15.0, 80.0, 10.0, 70.0, 5.0])

    hc = build_hcsmoe_clusters(vecs, keep_k=4)
    assert len(hc) == 4
    assert sorted(m for cl in hc for m in cl) == list(range(8))
    # Each twin pair must land in the same HC-SMoE cluster!
    for pair in ([0, 1], [2, 3], [4, 5], [6, 7]):
        assert sorted(pair) in [sorted(c) for c in hc]

    ms = build_msmoe_clusters(vecs, counts, keep_k=4)
    assert len(ms) == 4
    assert sorted(m for cl in ms for m in cl) == list(range(8))
    for pair in ([0, 1], [2, 3], [4, 5], [6, 7]):
        assert sorted(pair) in [sorted(c) for c in ms]


def test_slice_experts_and_gate_inplace_modes() -> None:
    """Verify _slice_experts_and_gate_inplace handles both slice_gate=True and slice_gate=False."""
    import torch.nn as nn
    from colab_maple_all_ratios_shootout import _slice_experts_and_gate_inplace

    class DummyExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(8, 16, 4))
            self.down_proj = nn.Parameter(torch.randn(8, 4, 8))
            self.num_experts = 8

    class DummyGate(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(8, 4))
            self.num_experts = 8

    class DummyLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.experts = DummyExperts()
            self.mlp.gate = DummyGate()

    layer_keep_gate = DummyLayer()
    _slice_experts_and_gate_inplace(layer_keep_gate, [0, 2, 5, 7], torch.device("cpu"), slice_gate=False)
    assert layer_keep_gate.mlp.experts.num_experts == 4
    assert layer_keep_gate.mlp.gate.num_experts == 8
    assert layer_keep_gate.mlp.gate.weight.shape[0] == 8

    layer_slice_gate = DummyLayer()
    _slice_experts_and_gate_inplace(layer_slice_gate, [0, 2, 5, 7], torch.device("cpu"), slice_gate=True)
    assert layer_slice_gate.mlp.experts.num_experts == 4
    assert layer_slice_gate.mlp.gate.num_experts == 4
    assert layer_slice_gate.mlp.gate.weight.shape[0] == 4
