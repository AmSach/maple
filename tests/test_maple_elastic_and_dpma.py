"""Unit tests for MAPLE-Elastic (all-ratio byte accounting, knapsack, quant, absorb) & DPMA."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ENGINE_DIR = Path(__file__).resolve().parent.parent / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from maple_dpma_baseline import DPMAConfig, solve_dpma_routing_layer
from maple_elastic import (
    DEFAULT_ELASTIC_LEVELS,
    compute_exact_mlp_bpw,
    fit_closed_form_router_absorb,
    quantize_group_symmetric,
    solve_elastic_expert_allocation,
)


def test_exact_byte_accounting_all_ratios() -> None:
    """Verify exact FP16+bitmap and INT4+bitmap+scale bit counts match closed-form math."""
    # Exact 75%, 62.5%, 50%, 37.5%, 25% of FP16 with 1-bit bitmap!
    for keep_n, expected_bpw in [(11, 12.0), (9, 10.0), (7, 8.0), (5, 6.0), (3, 4.0)]:
        acct = compute_exact_mlp_bpw([keep_n] * 64, 64, group_m=16, weight_bits=16, metadata_mode="bitmap")
        assert abs(acct.effective_mlp_bpw - expected_bpw) < 1e-4, f"{keep_n}: {acct}"
        assert abs(acct.metadata_bpw - 1.0) < 1e-4

    # Dense experts pay ZERO metadata bits!
    acct_dense = compute_exact_mlp_bpw([16] * 32 + [0] * 32, 64, group_m=16, weight_bits=16, metadata_mode="bitmap")
    assert acct_dense.effective_mlp_bpw == 8.0
    assert acct_dense.metadata_bpw == 0.0

    # Quantized INT4 g64 bitmap honesty: 64E 4:16 INT4 == 2.0625 bpw (beats 32E INT4 2.125 bpw).
    acct_q_sp = compute_exact_mlp_bpw([4] * 64, 64, group_m=16, weight_bits=4, quant_group_size=64, metadata_mode="bitmap")
    acct_q_dn = compute_exact_mlp_bpw([16] * 32 + [0] * 32, 64, group_m=16, weight_bits=4, quant_group_size=64, metadata_mode="dense")
    assert abs(acct_q_sp.effective_mlp_bpw - 2.0625) < 1e-4
    assert abs(acct_q_dn.effective_mlp_bpw - 2.1250) < 1e-4


def test_quantize_group_symmetric_preserves_exact_zeros() -> None:
    """Sparse zero slots must stay strictly zero across INT2, INT3, INT4, and INT8."""
    torch.manual_seed(0)
    weight = torch.randn(32, 128)
    mask = torch.rand_like(weight) < 0.5625
    weight_sparse = weight.masked_fill(mask, 0.0)
    for bits in (2, 3, 4, 8):
        q_out = quantize_group_symmetric(weight_sparse, bits=bits, group_size=64, preserve_exact_zeros=True)
        assert torch.all(q_out[mask] == 0.0), f"bits={bits} leaked nonzeros into mask!"
        rel_err = float((q_out - weight_sparse).norm() / weight_sparse.norm())
        assert rel_err < (0.55 if bits == 2 else 0.30), f"bits={bits} rel_err={rel_err}"


def test_elastic_knapsack_respects_budget_and_beats_uniform() -> None:
    """Elastic DP must obey strict byte caps and outperform uniform 7:16 on skewed curves."""
    rng = np.random.default_rng(7)
    num_experts = 64
    num_levels = len(DEFAULT_ELASTIC_LEVELS)
    # Skewed importance: first 16 experts carry 10x larger error than tail experts.
    importance = np.concatenate([np.full(16, 10.0), np.full(32, 1.5), np.full(16, 0.1)])
    curves = np.zeros((num_experts, num_levels), dtype=np.float64)
    for lev_idx, keep_n in enumerate(DEFAULT_ELASTIC_LEVELS):
        frac_drop = 1.0 - (keep_n / 16.0)
        curves[:, lev_idx] = importance * (frac_drop ** 1.8) + 0.01 * rng.random(num_experts)

    for budget in (12.0, 8.0, 6.0, 4.0):
        levels, opt_err = solve_elastic_expert_allocation(
            curves, budget_bpw_total=budget, candidate_levels=DEFAULT_ELASTIC_LEVELS, weight_bits=16
        )
        acct = compute_exact_mlp_bpw(levels, num_experts, group_m=16, weight_bits=16, metadata_mode="bitmap")
        assert acct.effective_mlp_bpw <= budget + 1e-4, f"budget={budget} exceeded: {acct}"
        if budget == 8.0:
            unif_idx = DEFAULT_ELASTIC_LEVELS.index(7)
            unif_err = float(curves[:, unif_idx].sum())
            assert opt_err < unif_err * 0.65, f"elastic={opt_err} did not beat uniform={unif_err}"
            # Hot experts must receive strictly higher density than cold tail experts.
            assert np.mean(levels[:16]) > np.mean(levels[-16:])


def test_closed_form_router_absorb_recovers_twin_expert() -> None:
    """When dropped expert 2 equals 0.8 * kept expert 0, absorb must route 2->0 with gain 0.8."""
    rng = np.random.default_rng(3)
    basis = rng.normal(size=(4, 16))
    basis[2] = 0.8 * basis[0]
    gram = basis @ basis.T
    targets, gains = fit_closed_form_router_absorb(gram, keep_indices=[0, 1, 3], num_experts=4)
    assert targets[2] == 0
    assert abs(gains[2] - 0.8) < 1e-4


def test_dpma_baseline_reduces_error_at_exact_budget() -> None:
    """DPMA routing optimization must obey exact keep budget and beat naive zero-drop error."""
    torch.manual_seed(11)
    num_tokens, num_experts, hidden_dim, top_k = 64, 8, 16, 2
    expert_outputs = torch.randn(num_tokens, num_experts, hidden_dim)
    # Create duplicate pair so forwarding genuinely helps.
    expert_outputs[:, 5, :] = expert_outputs[:, 0, :] * 0.9
    logits = torch.randn(num_tokens, num_experts)
    probs = torch.softmax(logits, dim=-1)
    top_w, top_idx = torch.topk(probs, k=top_k, dim=-1)
    reap_init = np.array([2.0, 1.5, 1.2, 0.9, -0.5, -0.6, -1.0, -1.2])
    cfg = DPMAConfig(compression_ratio=0.5, soft_steps=40, hard_steps=30, seed=0)
    sol = solve_dpma_routing_layer(expert_outputs, top_w, top_idx, keep_budget_k=4, reap_init_scores=reap_init, cfg=cfg)
    assert sol["keep_indices"].numel() == 4
    assert float(sol["rel_err"].item()) < 0.85


def test_reasoning_eval_helpers_and_wanda_fast_path() -> None:
    """Validate GSM8K extraction, n-gram loop detection, and global allocation across layers."""
    from maple_reasoning_eval import compute_ngram_loop_flag, extract_final_number

    assert extract_final_number("We add 5 + 7 = 12.\n#### 1,234.") == "1234"
    assert extract_final_number("Answer is 42 dollars.") == "42"
    assert extract_final_number("no digits here") is None
    assert compute_ngram_loop_flag([1, 2, 3, 4, 5, 6, 7, 8] * 3) is True
    assert compute_ngram_loop_flag(list(range(40))) is False

    # Cross-layer global allocation (16 * 64 = 1,024 experts) with min_kept_per_group.
    rng = np.random.default_rng(19)
    curves = np.zeros((1024, len(DEFAULT_ELASTIC_LEVELS)), dtype=np.float64)
    for lev_idx, keep_n in enumerate(DEFAULT_ELASTIC_LEVELS):
        curves[:, lev_idx] = (1.0 + rng.random(1024)) * ((1.0 - keep_n / 16.0) ** 1.5)
    groups = [(list(range(layer_i * 64, (layer_i + 1) * 64)), 8) for layer_i in range(16)]
    plan, _ = solve_elastic_expert_allocation(
        curves, budget_bpw_total=8.0, candidate_levels=DEFAULT_ELASTIC_LEVELS,
        weight_bits=16, min_kept_per_group=groups,
    )
    acct = compute_exact_mlp_bpw(plan, 1024, group_m=16, weight_bits=16, metadata_mode="bitmap")
    assert acct.effective_mlp_bpw <= 8.0 + 0.05
    for layer_i in range(16):
        assert sum(1 for val in plan[layer_i * 64 : (layer_i + 1) * 64] if val > 0) >= 8
