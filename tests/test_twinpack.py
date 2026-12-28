"""Unit tests for MAPLE-TwinPack optimal neuron split packing and Hungarian PermuteMerge."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from maple_twinpack import (
    allocate_twin_split,
    pack_twin_pair_neurons,
    pair_experts_greedy_max_cosine,
    permute_merge_twin_pair,
)


def test_pair_experts_and_optimal_union_split() -> None:
    # Two identical twin pairs.
    sigs = np.array([[1.0, 0.0], [0.0, 1.0], [0.99, 0.01], [0.02, 0.98]])
    pairs = pair_experts_greedy_max_cosine(sigs)
    assert {tuple(sorted(p)) for p in pairs} == {(0, 2), (1, 3)}

    sa = np.array([10.0, 9.0, 8.0, 1.0, 0.5, 0.1])
    sb = np.array([20.0, 1.0, 0.8, 0.4, 0.2, 0.1])
    ka, kb = allocate_twin_split(sa, sb, slot_width=6, min_each=1)
    assert ka + kb == 6
    # Expert A has 3 huge neurons + expert B has 1 huge neuron -> optimal keeps >= 3 from A!
    assert ka >= 3 and kb >= 1


def test_permute_merge_recovers_permuted_identical_expert_losslessly() -> None:
    torch.manual_seed(13)
    w_inter, h_dim = 16, 12
    gu_a = torch.randn(2 * w_inter, h_dim)
    dn_a = torch.randn(h_dim, w_inter)
    perm = torch.randperm(w_inter)
    gu_b = torch.cat([gu_a[:w_inter][perm], gu_a[w_inter:][perm]], dim=0)
    dn_b = dn_a[:, perm]

    gu_m, dn_m = permute_merge_twin_pair(gu_a, dn_a, gu_b, dn_b, 0.5, 0.5)
    assert torch.allclose(gu_m, gu_a, atol=1e-5)
    assert torch.allclose(dn_m, dn_a, atol=1e-5)

    sa = torch.linspace(10.0, 1.0, w_inter)
    sb = torch.linspace(20.0, 0.1, w_inter)
    gu_p, dn_p, ka, kb = pack_twin_pair_neurons(gu_a, dn_a, sa, gu_b, dn_b, sb, min_each=2)
    assert ka + kb == w_inter
    assert gu_p.shape == gu_a.shape and dn_p.shape == dn_a.shape
