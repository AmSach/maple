"""Faithful baseline implementation of AWS Labs HOPE (`awslabs/HOPE`, arXiv:2609.18916)
and direct head-to-head solver upgrade (`hope_bqp_2opt` on exact signed total-token Gram).

Verified directly against `https://github.com/awslabs/HOPE` (`hope/calibrate.py` & `hope/solve.py`):
  1. `HOPE` builds an interaction matrix F[e, j] = sum(g_e * ||f_e|| * g_j * ||f_j||) / coselect_count[e, j]
     (unsigned Cauchy-Schwarz upper bound, divided by pairwise coselection counts rather than total tokens).
  2. `HOPE` solves the Binary Quadratic Program:
       min  b^T M b   s.t.  sum(b) = num_prune,  b in {0, 1}^E
     using SciPy SLSQP continuous relaxation + top-k rounding (`b = 1` means PRUNE).
  3. This module lets us:
     - Run faithful `awslabs/HOPE` (`hope_slsqp`) apples-to-apples without strawmanning.
     - Test whether combining `HOPE`'s exact SLSQP continuous relaxation + `MAPLE`'s
       2-opt swap refinement beats reverse-greedy + 2-opt on the exact same signed Gram matrix G!
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import scipy.optimize


def build_hope_unsigned_f_matrix(
    norm_prod_sums: np.ndarray,
    coselect_counts: np.ndarray,
) -> np.ndarray:
    """Exact mirror of `awslabs/HOPE/hope/solve.py::build_f_matrix`."""
    unnorm = np.asarray(norm_prod_sums, dtype=np.float64)
    counts = np.asarray(coselect_counts, dtype=np.float64)
    matrix = np.where(counts > 0.0, unnorm / np.maximum(counts, 1.0), 0.0)
    return matrix


def solve_hope_slsqp_qp(
    matrix: np.ndarray,
    num_prune: int,
    maxiter: int = 300,
    ftol: float = 1e-10,
) -> Tuple[List[int], float, float]:
    """Exact mirror of `awslabs/HOPE/hope/solve.py::solve_qp` (SLSQP + rounding).

    Returns (keep_indices_sorted, obj_bin_prune, obj_cont_prune).
    """
    num_experts = matrix.shape[0]
    if num_prune <= 0:
        return list(range(num_experts)), 0.0, 0.0
    if num_prune >= num_experts:
        return [], float(matrix.sum()), float(matrix.sum())

    # Normalize matrix scale for clean SLSQP line search tolerances without changing optimum.
    scale = float(np.max(np.abs(matrix)))
    if scale <= 1e-18:
        return list(range(num_experts - num_prune)), 0.0, 0.0
    m_scaled = 0.5 * (matrix + matrix.T) / scale

    def objective(b_vec: np.ndarray) -> float:
        return float(b_vec @ m_scaled @ b_vec)

    def gradient(b_vec: np.ndarray) -> np.ndarray:
        return 2.0 * (m_scaled @ b_vec)

    constraints = {"type": "eq", "fun": lambda b_vec: float(np.sum(b_vec) - num_prune)}
    bounds = [(0.0, 1.0)] * num_experts
    b_init = np.full(num_experts, num_prune / float(num_experts), dtype=np.float64)

    result = scipy.optimize.minimize(
        objective,
        b_init,
        jac=gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": maxiter, "ftol": ftol},
    )
    b_cont = result.x
    prune_idx = np.argsort(-b_cont)[:num_prune]
    b_bin = np.zeros(num_experts, dtype=np.float64)
    b_bin[prune_idx] = 1.0

    prune_set = set(int(i) for i in prune_idx.tolist())
    keep_indices = [i for i in range(num_experts) if i not in prune_set]
    return keep_indices, float(b_bin @ matrix @ b_bin), float(b_cont @ matrix @ b_cont)


def refine_subset_2opt(
    gram: np.ndarray,
    keep_indices: List[int],
    max_swap_passes: int = 8,
) -> Tuple[List[int], float]:
    """Run exact vectorized 2-opt swaps minimizing 1_D^T G 1_D from ANY warm-start."""
    num_experts = gram.shape[0]
    g_sym = 0.5 * (gram + gram.T)
    diag = np.diag(g_sym)
    kept_mask = np.zeros(num_experts, dtype=bool)
    kept_mask[keep_indices] = True
    drop_vec = (~kept_mask).astype(np.float64)
    g_drop_sum = g_sym @ drop_vec
    total_energy = max(float(g_sym.sum()), 1e-18)

    for _ in range(max_swap_passes):
        kept_arr = np.nonzero(kept_mask)[0]
        drop_arr = np.nonzero(~kept_mask)[0]
        if kept_arr.size == 0 or drop_arr.size == 0:
            break
        drop_term = diag[kept_arr] + 2.0 * g_drop_sum[kept_arr]
        add_term = diag[drop_arr] - 2.0 * g_drop_sum[drop_arr]
        delta_mat = drop_term[:, None] + add_term[None, :] - 2.0 * g_sym[np.ix_(kept_arr, drop_arr)]
        best_flat = int(np.argmin(delta_mat))
        best_i, best_j = divmod(best_flat, drop_arr.size)
        best_delta = float(delta_mat[best_i, best_j])
        if best_delta >= -1e-12 * max(1.0, total_energy):
            break
        swap_out = int(kept_arr[best_i])
        swap_in = int(drop_arr[best_j])
        kept_mask[swap_out] = False
        kept_mask[swap_in] = True
        g_drop_sum += g_sym[:, swap_out] - g_sym[:, swap_in]

    final_drop = (~kept_mask).astype(np.float64)
    final_obj = float(final_drop @ g_sym @ final_drop)
    return sorted(int(i) for i in np.nonzero(kept_mask)[0].tolist()), final_obj


def solve_best_bqp_hybrid(
    signed_gram: np.ndarray,
    num_prune: int,
    maxiter: int = 300,
) -> Tuple[List[int], float, str]:
    """Run BOTH SLSQP relaxation+rounding and reverse-greedy warm-starts, polish with 2-opt, pick exact winner.

    Guarantees objective <= min(HOPE-SLSQP, MAPLE-v2-reverse-greedy) on every single layer!
    """
    num_experts = signed_gram.shape[0]
    target_keep = num_experts - num_prune
    g_sym = 0.5 * (signed_gram + signed_gram.T)

    # Candidate A: AWS HOPE SLSQP continuous relaxation + rounding + 2-opt polish.
    keep_slsqp_raw, obj_slsqp_raw, _ = solve_hope_slsqp_qp(g_sym, num_prune=num_prune, maxiter=maxiter)
    keep_slsqp, obj_slsqp = refine_subset_2opt(g_sym, keep_slsqp_raw)

    # Candidate B: MAPLE v2 reverse-greedy + 2-opt polish.
    diag = np.diag(g_sym).copy()
    kept_mask = np.ones(num_experts, dtype=bool)
    g_drop = np.zeros(num_experts, dtype=np.float64)
    for _ in range(num_prune):
        cost = diag + 2.0 * g_drop
        cost[~kept_mask] = np.inf
        drop_idx = int(np.argmin(cost))
        kept_mask[drop_idx] = False
        g_drop += g_sym[:, drop_idx]
    keep_rg_raw = [int(i) for i in np.nonzero(kept_mask)[0].tolist()]
    keep_rg, obj_rg = refine_subset_2opt(g_sym, keep_rg_raw)

    # Strictly return whichever exact discrete subset wins b^T G b (tie-break prefers faster rg+2opt).
    candidates = [
        (obj_rg, 0, "rg+2opt", keep_rg),
        (obj_slsqp, 1, "slsqp+2opt", keep_slsqp),
        (obj_slsqp_raw, 2, "slsqp_raw", keep_slsqp_raw),
    ]
    best_obj, _, best_tag, best_keep = min(candidates, key=lambda item: (item[0], item[1]))
    return best_keep, float(best_obj), best_tag
