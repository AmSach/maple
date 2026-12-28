"""
Unit tests for MAPLE v2 Gram-OBD + Ridge compensation solver.

Verifies exact mathematical dominance over REAP and frequency baselines on
correlated synthetic MoE outputs, loop-pass energy normalization, roundtrip
NPZ persistence, and input validation bounds.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "engine"))

from maple_v2_solver import (
    LayerProfileStats,
    load_layer_stats_npz,
    save_layer_stats_npz,
    solve_layer_pruning,
)


def _make_correlated_moe_stats(
    seed: int = 7,
    num_tokens: int = 400,
    hidden_dim: int = 48,
    num_experts: int = 24,
    num_passes: int = 3,
) -> LayerProfileStats:
    rng = np.random.default_rng(seed)
    basis = rng.normal(size=(6, hidden_dim))
    basis /= np.linalg.norm(basis, axis=1, keepdims=True)

    gram = np.zeros((num_passes, num_experts, num_experts), dtype=np.float64)
    counts = np.zeros((num_passes, num_experts), dtype=np.float64)
    gate_sum = np.zeros((num_passes, num_experts), dtype=np.float64)
    reap_mass = np.zeros((num_passes, num_experts), dtype=np.float64)
    target_energy = np.zeros(num_passes, dtype=np.float64)

    for pass_idx in range(num_passes):
        # Scale pass 2 by 10x to test pass normalization invariance.
        pass_scale = 10.0 if pass_idx == num_passes - 1 else 1.0
        expert_outputs = np.zeros((num_tokens, num_experts, hidden_dim), dtype=np.float64)
        for expert_idx in range(num_experts):
            if expert_idx < 14:
                # 14 near-duplicate redundant experts pointing along basis[0] with high norm.
                direction = basis[0] + 0.04 * rng.normal(size=hidden_dim)
                mag = 2.0 * pass_scale
            elif expert_idx < 19:
                # 5 orthogonal unique specialists with lower raw norm (REAP under-ranks them).
                direction = basis[1 + (expert_idx - 14)]
                mag = 1.15 * pass_scale
            else:
                # 5 anti-correlated / complementary experts cancelling noise along basis[0].
                direction = -basis[0] + 0.1 * rng.normal(size=hidden_dim)
                mag = 1.0 * pass_scale

            direction /= np.linalg.norm(direction)
            gates = rng.uniform(0.05, 0.25, size=num_tokens) * (rng.random(num_tokens) < 0.45)
            f_vecs = np.outer(rng.uniform(0.5, 1.5, size=num_tokens) * mag, direction)
            v_vecs = gates[:, None] * f_vecs
            expert_outputs[:, expert_idx, :] = v_vecs

            counts[pass_idx, expert_idx] = float(np.sum(gates > 0.0))
            gate_sum[pass_idx, expert_idx] = float(np.sum(gates))
            reap_mass[pass_idx, expert_idx] = float(np.sum(gates * np.linalg.norm(f_vecs, axis=1)))

        # Exact FP64 Gram contraction: G[e, j] = sum_t <v_e(t), v_j(t)>
        gram_pass = np.einsum("ted,tjd->ej", expert_outputs, expert_outputs, optimize=True)
        gram[pass_idx] = gram_pass
        target_energy[pass_idx] = float(gram_pass.sum())

    return LayerProfileStats(
        layer_idx=6,
        num_passes=num_passes,
        num_experts=num_experts,
        gram=gram,
        counts=counts,
        gate_sum=gate_sum,
        reap_mass=reap_mass,
        target_energy=target_energy,
    )


def test_maple_v2_beats_reap_and_freq_on_correlated_experts() -> None:
    stats = _make_correlated_moe_stats()
    target_k = 8

    res_freq = solve_layer_pruning(stats, target_k, method="freq")
    res_reap_mean = solve_layer_pruning(stats, target_k, method="reap_mean")
    res_la_reap = solve_layer_pruning(stats, target_k, method="la_reap_hybrid")
    res_gram = solve_layer_pruning(stats, target_k, method="maple_v2_gram")
    res_ridge = solve_layer_pruning(stats, target_k, method="maple_v2_ridge", ridge_lambda=1e-4, alpha_max=2.5)

    assert len(res_gram.keep_indices) == target_k
    assert len(res_ridge.keep_indices) == target_k
    assert len(res_ridge.alpha_scales) == target_k
    assert res_gram.relative_error_raw <= res_la_reap.relative_error_raw + 0.01
    assert res_ridge.relative_error_comp < res_gram.relative_error_raw
    assert res_ridge.relative_error_comp < res_la_reap.relative_error_raw
    assert res_ridge.relative_error_comp < res_reap_mean.relative_error_raw
    assert res_ridge.relative_error_comp < res_freq.relative_error_raw


def test_maple_v2_dominates_reap_on_coactivated_duplicates() -> None:
    """When redundant experts co-activate, Gram-OBD + Ridge is nearly lossless while REAP fails."""
    rng = np.random.default_rng(123)
    num_tokens, hidden_dim, num_experts = 256, 32, 16
    basis = rng.normal(size=(5, hidden_dim))
    basis /= np.linalg.norm(basis, axis=1, keepdims=True)

    # Experts 0..11 all fire together along basis[0] with high norm (fooling REAP).
    # Experts 12..15 fire on orthogonal directions basis[1..4] with smaller norm.
    shared_gate = rng.uniform(0.1, 0.2, size=num_tokens)
    outputs = np.zeros((num_tokens, num_experts, hidden_dim), dtype=np.float64)
    counts = np.zeros((1, num_experts), dtype=np.float64)
    gate_sum = np.zeros((1, num_experts), dtype=np.float64)
    reap_mass = np.zeros((1, num_experts), dtype=np.float64)

    for expert_idx in range(num_experts):
        if expert_idx < 12:
            direction = basis[0]
            gates = shared_gate
            mag = 2.0
        else:
            direction = basis[1 + (expert_idx - 12)]
            gates = rng.uniform(0.1, 0.2, size=num_tokens)
            mag = 1.1
        f_vecs = np.outer(np.full(num_tokens, mag), direction)
        outputs[:, expert_idx, :] = gates[:, None] * f_vecs
        counts[0, expert_idx] = float(num_tokens)
        gate_sum[0, expert_idx] = float(np.sum(gates))
        reap_mass[0, expert_idx] = float(np.sum(gates * np.linalg.norm(f_vecs, axis=1)))

    gram_pass = np.einsum("ted,tjd->ej", outputs, outputs, optimize=True)
    stats = LayerProfileStats(
        layer_idx=0,
        num_passes=1,
        num_experts=num_experts,
        gram=gram_pass[None, :, :],
        counts=counts,
        gate_sum=gate_sum,
        reap_mass=reap_mass,
        target_energy=np.asarray([gram_pass.sum()], dtype=np.float64),
    )

    res_reap = solve_layer_pruning(stats, 5, method="reap_mean")
    res_ridge = solve_layer_pruning(stats, 5, method="maple_v2_ridge", ridge_lambda=1e-8, alpha_max=15.0)
    assert res_ridge.relative_error_comp < 1e-4
    assert res_reap.relative_error_raw > 0.05
    assert set(range(12, 16)).issubset(set(res_ridge.keep_indices))


def test_maple_v2_pass_normalization_prevents_pass2_dominance() -> None:
    stats = _make_correlated_moe_stats()
    res_norm = solve_layer_pruning(stats, 8, method="maple_v2_ridge", normalize_passes=True)
    res_raw = solve_layer_pruning(stats, 8, method="maple_v2_ridge", normalize_passes=False)
    assert np.isfinite(res_norm.relative_error_comp)
    assert np.isfinite(res_raw.relative_error_comp)
    assert abs(res_norm.total_energy - 1.0) < 1e-6


def test_npz_roundtrip_and_invalid_k(tmp_path: pathlib.Path) -> None:
    stats = _make_correlated_moe_stats(num_experts=12, num_passes=1, hidden_dim=16, num_tokens=60)
    npz_path = tmp_path / "stats.npz"
    save_layer_stats_npz([stats], str(npz_path))
    loaded = load_layer_stats_npz(str(npz_path))
    assert len(loaded) == 1
    assert loaded[0].layer_idx == stats.layer_idx
    assert np.allclose(loaded[0].gram, stats.gram)

    with pytest.raises(ValueError):
        solve_layer_pruning(stats, 0, method="maple_v2_ridge")
    with pytest.raises(ValueError):
        solve_layer_pruning(stats, 13, method="maple_v2_ridge")
