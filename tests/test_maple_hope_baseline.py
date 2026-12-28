"""Tests verifying faithful AWS HOPE baseline + exact signed Gram & hybrid BQP upgrades."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from maple_baselines_hope import (
    build_hope_unsigned_f_matrix,
    refine_subset_2opt,
    solve_best_bqp_hybrid,
    solve_hope_slsqp_qp,
)


def test_exact_signed_total_token_gram_beats_unsigned_hope_on_cancelling_experts() -> None:
    """When two experts cancel (cos=-1) and one rare outlier pair fires once, HOPE drops the wrong pair."""
    # 4 experts over 100 tokens:
    #   e0 & e1 cancel each other on every token (v0 = +2, v1 = -2 -> net output 0; dropping BOTH = 0 error!).
    #   e2 & e3 are active orthogonal specialists contributing real output on 99 tokens (v2=1.5, v3=1.5).
    #   On 1 single rare token, e2 & e3 spike to norm 8 (coselect_count=1 -> huge norm_prod/count!).
    num_tokens = 100
    gated = np.zeros((num_tokens, 4, 2), dtype=np.float64)
    gated[:, 0, 0] = 2.0
    gated[:, 1, 0] = -2.0
    gated[:99, 2, 1] = 1.5
    gated[1:100, 3, 0] = 1.5  # minimal overlap except token 1..98
    gated[0, 2, 1] = 8.0
    gated[0, 3, 0] = 8.0

    # Build unsigned HOPE F-matrix (norm_prod_sums / coselect_counts) as in awslabs/HOPE.
    norms = np.linalg.norm(gated, axis=-1)  # [N, 4]
    active = norms > 0.0
    norm_prod_sums = norms.T @ norms
    coselect_counts = active.astype(np.float64).T @ active.astype(np.float64)
    hope_f = build_hope_unsigned_f_matrix(norm_prod_sums, coselect_counts)

    # Exact signed total-token Gram matrix G = sum_t v_t v_t^T (no unsigned abs, no /coselect_counts distortion).
    signed_gram = np.einsum("ted,tjd->ej", gated, gated)

    hope_keep, _, _ = solve_hope_slsqp_qp(hope_f, num_prune=2, maxiter=200)
    best_keep, best_err, _ = solve_best_bqp_hybrid(signed_gram, num_prune=2, maxiter=200)

    # Measure TRUE squared output error ||y_full - y_kept||^2 for both kept sets.
    y_full = gated.sum(axis=1)
    hope_err = float(np.sum((y_full - gated[:, hope_keep, :].sum(axis=1)) ** 2))
    maple_err = float(np.sum((y_full - gated[:, best_keep, :].sum(axis=1)) ** 2))

    # Best choice keeps {2, 3} and drops the cancelling pair {0, 1} -> EXACT ZERO error!
    assert best_keep == [2, 3]
    assert maple_err < 1e-10
    assert maple_err < hope_err
    assert np.isclose(best_err, 0.0, atol=1e-10)


def test_hybrid_bqp_never_worse_than_slsqp_or_2opt() -> None:
    """solve_best_bqp_hybrid must always achieve objective <= standalone SLSQP."""
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(100, 16, 8))
    gram = np.einsum("ted,tjd->ej", raw, raw)

    k_slsqp, o_slsqp, _ = solve_hope_slsqp_qp(gram, num_prune=8, maxiter=200)
    _, o_slsqp_2opt = refine_subset_2opt(gram, k_slsqp)
    best_keep, o_best, _ = solve_best_bqp_hybrid(gram, num_prune=8, maxiter=200)

    assert len(best_keep) == 8
    assert o_best <= o_slsqp + 1e-9
    assert o_best <= o_slsqp_2opt + 1e-9
