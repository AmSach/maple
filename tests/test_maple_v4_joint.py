"""Unit tests for MAPLE v4 joint (k_l, b_l) DP, Fisher Gram, and quant-noise robustness."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from maple_v4_joint_optimizer import (
    build_joint_choices_from_stats,
    compute_fisher_weighted_gram,
    select_experts_quant_robust,
    solve_joint_kb_knapsack_dp,
)


def test_joint_kb_dp_strictly_beats_fixed_bit_and_fixed_k() -> None:
    """At identical byte budget, joint (k_l, b_l) must dominate both decoupled baselines."""
    # Layer 0: highly redundant -> prefers 32@4bit over 64@2bit.
    # Layer 1: very diverse/starved -> prefers 64@2bit over 32@4bit.
    error_curves = {
        0: {32: 0.015, 48: 0.012, 64: 0.010},
        1: {32: 0.350, 48: 0.140, 64: 0.050},
    }
    params_per_expert = 1_000_000
    all_choices = build_joint_choices_from_stats(
        error_curves=error_curves,
        params_per_expert=params_per_expert,
        bit_widths=(2.0, 4.0),
        num_total_experts=64,
        default_quant_scale=1.2,
    )
    # Budget exactly equals 2 * 64 * 2-bit = 32 MB (same as 32@4bit + 64@2bit).
    byte_budget = 32 * 1024 * 1024
    # Build exact budget matching 32@4b (16 MB) + 64@2b (16 MB) = 32,000,000 B.
    exact_budget = 32_000_000
    joint_res = solve_joint_kb_knapsack_dp(all_choices, byte_budget=exact_budget, budget_unit_bytes=250_000)

    # Decoupled baseline 1: fixed 2-bit across both layers.
    only_2b = {li: [c for c in opts if c.bit_width == 2.0] for li, opts in all_choices.items()}
    res_2b = solve_joint_kb_knapsack_dp(only_2b, byte_budget=exact_budget, budget_unit_bytes=250_000)

    # Decoupled baseline 2: fixed k=32 (or 48) across both layers.
    only_k32 = {li: [c for c in opts if c.num_experts == 32] for li, opts in all_choices.items()}
    res_k32 = solve_joint_kb_knapsack_dp(only_k32, byte_budget=exact_budget, budget_unit_bytes=250_000)

    assert joint_res.total_bytes_used <= exact_budget
    assert joint_res.optimal_objective < res_2b.optimal_objective
    assert joint_res.optimal_objective < res_k32.optimal_objective
    assert joint_res.choices[0].num_experts == 32 and joint_res.choices[0].bit_width == 4.0
    assert joint_res.choices[1].num_experts == 64 and joint_res.choices[1].bit_width == 2.0
    assert "--tensor-type" in joint_res.llama_quantize_tensor_types


def test_fisher_weighted_gram_prioritizes_high_curvature_channel() -> None:
    """When channel 0 carries 100x Fisher curvature, Gram must reflect channel 0 over channel 1."""
    rng = np.random.default_rng(3)
    gated = np.zeros((20, 2, 2), dtype=np.float64)
    # Expert 0 writes strictly to high-Fisher channel 0; Expert 1 writes larger norm to dead channel 1.
    gated[:, 0, 0] = rng.normal(1.0, 0.1, size=20)
    gated[:, 1, 1] = rng.normal(2.5, 0.1, size=20)
    fisher_diag = np.array([100.0, 0.01])

    gram_f, total_f = compute_fisher_weighted_gram(gated, fisher_diag)
    assert gram_f[0, 0] > 50.0 * gram_f[1, 1]
    assert total_f > gram_f[0, 0]


def test_quant_robust_selection_prefers_smooth_duplicate_expert() -> None:
    """Given two identical clean experts, robust selector must drop the fragile high-quant-noise one."""
    # Experts 0 and 1 produce identical clean outputs; Expert 2 is orthogonal.
    clean_gram = np.array([
        [10.0, 10.0, 0.0],
        [10.0, 10.0, 0.0],
        [0.0, 0.0, 9.0],
    ], dtype=np.float64)
    # Expert 0 suffers huge quantization error; Expert 1 is smooth.
    quant_noise = np.array([4.0, 0.1, 0.1], dtype=np.float64)

    kept = select_experts_quant_robust(clean_gram, quant_noise, target_experts=2, noise_weight=1.0)
    assert kept == [1, 2], f"Expected smooth expert 1 + orthogonal expert 2, got {kept}"
