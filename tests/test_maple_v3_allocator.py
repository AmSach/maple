"""Unit tests for MAPLE v3 exact DP non-uniform allocator and zero-cost expert absorption."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from maple_v3_allocator import solve_exact_dp_budget_allocation
from maple_v3_router_absorb import absorb_dropped_experts_closed_form


def test_exact_dp_beats_uniform_on_asymmetric_layer_curves() -> None:
    """DP must shift experts from flat redundant layers to steep sensitive layers."""
    # Layer 0 (flat): error stays tiny even at k=4.
    # Layer 1 (steep, looped w=3): error spikes hard below k=12.
    curves = {
        0: {4: 0.02, 8: 0.015, 12: 0.01},
        1: {4: 0.40, 8: 0.18, 12: 0.04},
    }
    weights = {0: 1.0, 1: 3.0}
    alloc, opt_obj = solve_exact_dp_budget_allocation(curves, total_budget=16, layer_weights=weights)

    uniform_obj = weights[0] * curves[0][8] + weights[1] * curves[1][8]
    assert alloc == {0: 4, 1: 12}
    assert sum(alloc.values()) == 16
    assert opt_obj < uniform_obj


def test_zero_cost_closed_form_absorption_cuts_post_deletion_mse() -> None:
    """Closed-form Ridge absorption must strictly cut TRUE post-deletion fallback MSE."""
    torch.manual_seed(21)
    num_tokens, num_experts, d_ff, hidden_dim, top_k = 128, 16, 12, 24, 4
    router_logits = torch.randn(num_tokens, num_experts)
    # Give surviving experts correlated representations so absorption recovers missing directions.
    shared_mid = torch.randn(num_tokens, d_ff)
    expert_mid = 0.65 * shared_mid.unsqueeze(1) + 0.55 * torch.randn(num_tokens, num_experts, d_ff)
    down_weights = torch.randn(num_experts, hidden_dim, d_ff) * 0.25

    keep_mask = torch.zeros(num_experts, dtype=torch.bool)
    keep_mask[:8] = True

    updated_down, metrics = absorb_dropped_experts_closed_form(
        router_logits=router_logits,
        expert_mid_acts=expert_mid,
        down_weights=down_weights,
        keep_mask=keep_mask,
        top_k=top_k,
        norm_topk=True,
        ridge_lambda=1e-2,
        max_relative_delta=0.45,
    )
    assert updated_down.shape == down_weights.shape
    assert torch.isfinite(updated_down).all()
    # Dropped expert weights stay strictly untouched.
    assert torch.equal(updated_down[8:], down_weights[8:])
    assert metrics.error_after_mse < metrics.error_before_mse
    assert metrics.error_reduction_pct > 10.0, f"Expected >10% drop, got {metrics}"
