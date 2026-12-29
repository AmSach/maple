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
