"""
MAPLE v2 Exact Expert Pruning & Closed-Form Compensation Solver.

Implements apples-to-apples pruning algorithms over shared per-layer runtime
profiling statistics collected in a single calibration pass (supports both
standard MoE layers and looped MoE layers with multiple passes p = 0..P-1):

  1. freq             : Routing frequency count sum_p count[p, e].
  2. reap_mean        : Standard REAP saliency E[g_e * ||f_e||_2 | routed].
  3. reap_mass        : Energy-weighted REAP mass sum_x g_e(x) * ||f_e(x)||_2.
  4. la_reap_mean     : Pass-stratified max/weighted mean REAP across loop passes.
  5. la_reap_mass     : Pass-stratified max/weighted mass REAP across loop passes.
  6. la_reap_hybrid   : Loop-aware geometric/hybrid pass-stratified REAP baseline.
  7. maple_v2_gram    : Reverse-greedy Schur-complement / OBD subset selection over
                        the exact pass-weighted output Gram matrix:
                          G[e, j] = sum_p w_p * sum_x <v_{p,e}(x), v_{p,j}(x)> / Z_p
                        minimizing ||y - sum_{e in S} v_e||_2^2 WITHOUT rescaling.
                        Unlike REAP, this explicitly models pairwise expert
                        collinearity, redundancy, and destructive cancellation.
  8. maple_v2_ridge   : Exact Schur-complement / OBD subset selection optimizing
                        the ridge-compensated reconstruction residual:
                          min_{|S|=k, alpha_S} ||y - sum_{e in S} alpha_e v_e||_2^2
                                               + lambda * ||alpha_S - 1||_2^2
                        followed by 2-opt pairwise swap refinement and clamped
                        closed-form Ridge coefficients alpha_S to fold into
                        W_down[e] (or ffn_down_exps.scale[e]) before quantization.

All math executes in FP64 for numerical stability during matrix downdates and
Cholesky / linear solves. Zero external dependencies beyond NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class LayerProfileStats:
    """Per-layer activation and output-Gram statistics across P loop passes.

    For non-looped architectures (e.g. Qwen4), P = 1.
    For looped architectures (e.g. Inkling-2-Mini L6-L17), P = 3.
    """

    layer_idx: int
    num_passes: int
    num_experts: int
    # Exact formula: gram[p, e, j] = sum_{x in D} <v_{p,e}(x), v_{p,j}(x)>
    # where v_{p,e}(x) = g_{p,e}(x) * f_{p,e}(x) is the gated expert output vector.
    gram: np.ndarray  # float64 [P, E, E]
    # Exact formula: counts[p, e] = sum_{x in D} I(e in TopK_p(x))
    counts: np.ndarray  # float64 [P, E]
    # Exact formula: gate_sum[p, e] = sum_{x in D} g_{p,e}(x)
    gate_sum: np.ndarray  # float64 [P, E]
    # Exact formula: reap_mass[p, e] = sum_{x in D} g_{p,e}(x) * ||f_{p,e}(x)||_2
    reap_mass: np.ndarray  # float64 [P, E]
    # Exact formula: target_energy[p] = sum_{x in D} ||sum_e v_{p,e}(x)||_2^2 = 1^T G_p 1
    target_energy: np.ndarray  # float64 [P]
    # Optional sum of raw squared output norms: norm2_sum[p, e] = sum_{x in D} ||v_{p,e}(x)||_2^2
    norm2_sum: Optional[np.ndarray] = None  # float64 [P, E]

    def validate(self) -> None:
        if self.gram.shape != (self.num_passes, self.num_experts, self.num_experts):
            raise ValueError(f"Layer {self.layer_idx}: gram shape mismatch {self.gram.shape}")
        if self.counts.shape != (self.num_passes, self.num_experts):
            raise ValueError(f"Layer {self.layer_idx}: counts shape mismatch {self.counts.shape}")
        if self.reap_mass.shape != (self.num_passes, self.num_experts):
            raise ValueError(f"Layer {self.layer_idx}: reap_mass shape mismatch {self.reap_mass.shape}")
        if not np.all(np.isfinite(self.gram)):
            raise ValueError(f"Layer {self.layer_idx}: non-finite values in gram matrix")


@dataclass
class PruningResult:
    """Output of a single-layer pruning solver call."""

    layer_idx: int
    method: str
    keep_indices: List[int]
    # Closed-form compensation multipliers aligned with keep_indices (1.0 if uncompensated).
    alpha_scales: List[float]
    # Fraction of output energy unexplained by kept subset (lower is better, 0.0 is lossless).
    relative_error_raw: float
    # Fraction of output energy unexplained AFTER applying alpha_scales (lower is better).
    relative_error_comp: float
    # Baseline unpruned full output energy 1^T G 1 used as denominator.
    total_energy: float
    # Mean off-diagonal cosine redundancy among the dropped vs kept experts.
    dropped_mean_max_cosine: float


def build_normalized_gram(
    stats: LayerProfileStats,
    pass_weights: Optional[np.ndarray] = None,
    normalize_passes: bool = True,
    symmetrize: bool = True,
    diag_jitter: float = 1e-12,
) -> Tuple[np.ndarray, float]:
    """Combine per-pass Gram matrices into a single symmetric PSD FP64 matrix.

    Step 1: Optionally normalize each loop pass by its own total output energy
            (1^T G_p 1) so late high-magnitude passes cannot drown out pass 0.
    Step 2: Apply pass importance weights (default uniform across passes).
    Step 3: Symmetrize floating-point noise and add tiny diagonal jitter for stability.
    """
    num_passes = stats.num_passes
    if pass_weights is None:
        weights = np.full(num_passes, 1.0 / max(1, num_passes), dtype=np.float64)
    else:
        weights = np.asarray(pass_weights, dtype=np.float64)
        if weights.shape != (num_passes,):
            raise ValueError(f"pass_weights shape {weights.shape} != ({num_passes},)")
        weights = weights / np.maximum(weights.sum(), 1e-12)

    combined = np.zeros((stats.num_experts, stats.num_experts), dtype=np.float64)
    ones = np.ones(stats.num_experts, dtype=np.float64)
    for pass_idx in range(num_passes):
        gram_pass = np.asarray(stats.gram[pass_idx], dtype=np.float64)
        if symmetrize:
            gram_pass = 0.5 * (gram_pass + gram_pass.T)
        energy_pass = float(stats.target_energy[pass_idx])
        if energy_pass <= 0.0:
            energy_pass = float(ones @ gram_pass @ ones)
        if normalize_passes and energy_pass > 1e-18:
            scale = 1.0 / energy_pass
        else:
            scale = 1.0
        combined += weights[pass_idx] * scale * gram_pass

    if symmetrize:
        combined = 0.5 * (combined + combined.T)

    # Exact formula: total_energy = 1^T G 1 = sum_x ||y(x)||_2^2 (weighted across passes).
    total_energy = float(ones @ combined @ ones)
    if total_energy <= 1e-18:
        total_energy = float(np.maximum(np.trace(combined), 1e-18))

    if diag_jitter > 0.0:
        combined = combined + np.eye(stats.num_experts, dtype=np.float64) * (diag_jitter * max(1.0, total_energy))

    return combined, total_energy


def compute_ridge_alphas(
    gram: np.ndarray,
    keep_idx: np.ndarray,
    ridge_lambda: float = 1e-3,
    alpha_min: float = 0.70,
    alpha_max: float = 1.40,
) -> np.ndarray:
    """Solve closed-form ridge compensation centered around identity (alpha = 1).

    Exact formula:
      min_{alpha} ||y - V_S alpha||_2^2 + lambda_eff * ||alpha - 1||_2^2
      => (G_{S,S} + lambda_eff * I) (alpha - 1) = G_{S,:} 1 - G_{S,S} 1 = G_{S,D} 1
      => alpha = 1 + (G_{S,S} + lambda_eff * I)^{-1} G_{S,D} 1

    Centering the penalty at 1 (rather than 0) prevents shrinking active experts
    when an expert is orthogonal to all dropped experts.
    Scaling ridge_lambda relative to mean(diag(G_{S,S})) makes it scale-invariant.
    """
    num_experts = gram.shape[0]
    keep_arr = np.asarray(keep_idx, dtype=np.int64)
    if keep_arr.size == 0:
        return np.array([], dtype=np.float64)

    drop_mask = np.ones(num_experts, dtype=bool)
    drop_mask[keep_arr] = False
    drop_arr = np.nonzero(drop_mask)[0]
    if drop_arr.size == 0:
        return np.ones(keep_arr.size, dtype=np.float64)

    gram_ss = gram[np.ix_(keep_arr, keep_arr)]
    rhs = gram[np.ix_(keep_arr, drop_arr)].sum(axis=1)
    mean_diag = float(np.mean(np.diag(gram_ss)))
    lambda_eff = max(ridge_lambda * max(mean_diag, 1e-18), 1e-18)

    system = gram_ss + lambda_eff * np.eye(keep_arr.size, dtype=np.float64)
    try:
        delta = np.linalg.solve(system, rhs)
    except np.linalg.LinAlgError:
        delta, *_ = np.linalg.lstsq(system, rhs, rcond=None)

    alpha = np.clip(1.0 + delta, alpha_min, alpha_max)
    return alpha


def evaluate_subset_error(
    gram: np.ndarray,
    total_energy: float,
    keep_idx: np.ndarray,
    alpha_scales: Optional[np.ndarray] = None,
) -> float:
    """Compute exact normalized squared output error ||y - V_S alpha||^2 / ||y||^2.

    Exact formula:
      With beta_e = alpha_e if e in S else 0, residual r = beta - 1:
      err = r^T G r / (1^T G 1)
    """
    num_experts = gram.shape[0]
    residual = -np.ones(num_experts, dtype=np.float64)
    if keep_idx.size > 0:
        if alpha_scales is None:
            residual[keep_idx] = 0.0
        else:
            residual[keep_idx] = alpha_scales - 1.0
    err = float(residual @ gram @ residual)
    return max(0.0, err) / max(total_energy, 1e-18)


def _mean_max_cosine(gram: np.ndarray, keep_idx: np.ndarray) -> float:
    """Measure average max cosine similarity of each dropped expert to surviving ones."""
    num_experts = gram.shape[0]
    drop_mask = np.ones(num_experts, dtype=bool)
    drop_mask[keep_idx] = False
    drop_arr = np.nonzero(drop_mask)[0]
    if drop_arr.size == 0 or keep_idx.size == 0:
        return 0.0
    diag = np.sqrt(np.maximum(np.diag(gram), 1e-18))
    cos_dk = gram[np.ix_(drop_arr, keep_idx)] / (diag[drop_arr, None] * diag[None, keep_idx])
    return float(np.mean(np.max(np.clip(cos_dk, -1.0, 1.0), axis=1)))


def _score_baseline_indices(
    stats: LayerProfileStats,
    method: str,
    target_experts: int,
) -> List[int]:
    """Compute top-k expert indices for scalar saliency baselines."""
    counts = np.maximum(stats.counts.astype(np.float64), 0.0)
    reap_mass = np.maximum(stats.reap_mass.astype(np.float64), 0.0)
    # Exact formula: conditional mean REAP = sum(g * ||f||) / max(count, 1)
    reap_mean = np.where(counts > 0.0, reap_mass / np.maximum(counts, 1.0), 0.0)

    if method == "freq":
        scores = counts.sum(axis=0)
    elif method == "reap_mean":
        tot_mass = reap_mass.sum(axis=0)
        tot_cnt = counts.sum(axis=0)
        scores = np.where(tot_cnt > 0.0, tot_mass / np.maximum(tot_cnt, 1.0), 0.0)
    elif method == "reap_mass":
        scores = reap_mass.sum(axis=0)
    elif method == "la_reap_mean":
        # Loop-aware pass-stratified REAP (normalized per pass, max + mean blend)
        pass_norm = reap_mean / np.maximum(reap_mean.sum(axis=1, keepdims=True), 1e-18)
        scores = 0.5 * pass_norm.max(axis=0) + 0.5 * pass_norm.mean(axis=0)
    elif method == "la_reap_mass":
        pass_norm = reap_mass / np.maximum(reap_mass.sum(axis=1, keepdims=True), 1e-18)
        scores = pass_norm.mean(axis=0)
    elif method == "la_reap_hybrid":
        # Pass-stratified hybrid: preserves specialists critical in ANY single loop pass
        # while rewarding total energy mass across passes (matching la_reap_hybrid design).
        pass_norm = reap_mass / np.maximum(reap_mass.sum(axis=1, keepdims=True), 1e-18)
        scores = 0.60 * pass_norm.mean(axis=0) + 0.40 * pass_norm.max(axis=0)
    else:
        raise ValueError(f"Unknown baseline method: {method}")

    order = np.argsort(-scores, kind="mergesort")
    return sorted(int(idx) for idx in order[:target_experts])


def _solve_gram_uncompensated(
    gram: np.ndarray,
    total_energy: float,
    target_experts: int,
    max_swap_passes: int = 4,
) -> List[int]:
    """Minimize ||sum_{e in D} v_e||^2 = 1_D^T G 1_D via reverse-greedy + 2-opt swaps.

    Step 1: Start with all E experts kept (D = empty). At each deletion step, pick
            the expert j in S whose addition to D produces the smallest increase in
            1_D^T G 1_D:
              delta_err(j) = G[j, j] + 2 * (G[j, :] @ 1_D).
            Notice this EXACTLY accounts for pairwise expert correlations!
            Dropping an expert whose output partially cancels existing dropped
            experts can even DECREASE error relative to dropping an orthogonal one.
    Step 2: Run deterministic 2-opt swap refinement (swap kept k with dropped d)
            until no improving pair exists or max_swap_passes is reached.
    """
    num_experts = gram.shape[0]
    if target_experts >= num_experts:
        return list(range(num_experts))

    diag = np.diag(gram).copy()
    kept_mask = np.ones(num_experts, dtype=bool)
    # Exact formula: g_drop_sum[j] = (G @ 1_D)[j] = sum_{d in D} G[j, d]
    g_drop_sum = np.zeros(num_experts, dtype=np.float64)

    num_to_drop = num_experts - target_experts
    for _ in range(num_to_drop):
        marginal_cost = diag + 2.0 * g_drop_sum
        marginal_cost[~kept_mask] = np.inf
        drop_idx = int(np.argmin(marginal_cost))
        kept_mask[drop_idx] = False
        g_drop_sum += gram[:, drop_idx]

    # Step 2: 2-opt swap refinement for exact local optimality.
    for _ in range(max_swap_passes):
        kept_arr = np.nonzero(kept_mask)[0]
        drop_arr = np.nonzero(~kept_mask)[0]
        # Exact formula for swapping kept k -> dropped and dropped d -> kept:
        # delta = (G[k,k] + 2*g_drop[k]) - (G[d,d] + 2*(g_drop[d] - G[d,d])) - 2*G[k,d]
        #       = (G[k,k] + 2*g_drop[k]) + (G[d,d] - 2*g_drop[d]) - 2*G[k,d]
        drop_term = diag[kept_arr] + 2.0 * g_drop_sum[kept_arr]
        add_term = diag[drop_arr] - 2.0 * g_drop_sum[drop_arr]
        delta_mat = drop_term[:, None] + add_term[None, :] - 2.0 * gram[np.ix_(kept_arr, drop_arr)]
        best_flat = int(np.argmin(delta_mat))
        best_i, best_j = divmod(best_flat, drop_arr.size)
        best_delta = float(delta_mat[best_i, best_j])
        if best_delta >= -1e-12 * max(1.0, total_energy):
            break
        swap_out = int(kept_arr[best_i])
        swap_in = int(drop_arr[best_j])
        kept_mask[swap_out] = False
        kept_mask[swap_in] = True
        g_drop_sum += gram[:, swap_out] - gram[:, swap_in]

    return sorted(int(idx) for idx in np.nonzero(kept_mask)[0])


def _solve_gram_ridge_obd(
    gram: np.ndarray,
    total_energy: float,
    target_experts: int,
    ridge_lambda: float = 1e-3,
    max_swap_passes: int = 3,
    swap_candidate_pool: int = 24,
) -> List[int]:
    """Minimize ridge-compensated reconstruction error via exact Schur-complement OBD.

    Step 1: Define regularized Gram H = G + lambda_eff * I and target b = G @ 1 + lambda_eff * 1.
            For any kept subset S, optimal alpha_S = H_{S,S}^{-1} b_S and minimal objective is:
              J(S) = const - b_S^T H_{S,S}^{-1} b_S.
    Step 2: Maintain inv_h = H_{S,S}^{-1} and alpha_S = inv_h @ b_S during reverse deletion.
            Exact formula (Optimal Brain Damage / Schur complement deletion cost):
              delta_J(e) = alpha_e^2 / inv_h[e, e]
            Dropping the expert with smallest delta_J(e) is EXACT over all linear
            combinations of surviving experts (no independence approximation!).
    Step 3: Perform fast rank-1 Woodbury downdate of inv_h and alpha_S in O(|S|^2).
    Step 4: Optional 2-opt refinement over the top swap candidates ranked by residual
            gradient (exact closed-form objective check for each candidate swap).
    """
    num_experts = gram.shape[0]
    if target_experts >= num_experts:
        return list(range(num_experts))

    mean_diag = float(np.mean(np.diag(gram)))
    lambda_eff = max(ridge_lambda * max(mean_diag, 1e-18), 1e-18)
    ones = np.ones(num_experts, dtype=np.float64)
    h_full = gram + lambda_eff * np.eye(num_experts, dtype=np.float64)
    b_full = gram @ ones + lambda_eff * ones

    active: List[int] = list(range(num_experts))
    # Use pseudo-inverse guard only if matrix is pathologically singular.
    try:
        inv_h = np.linalg.inv(h_full)
    except np.linalg.LinAlgError:
        inv_h = np.linalg.pinv(h_full)
    alpha = inv_h @ b_full

    num_to_drop = num_experts - target_experts
    for _ in range(num_to_drop):
        diag_inv = np.maximum(np.diag(inv_h), 1e-24)
        # Exact OBD deletion loss in objective J(S) = const - b_S^T H_{S,S}^{-1} b_S.
        obd_cost = (alpha * alpha) / diag_inv
        pos_drop = int(np.argmin(obd_cost))

        # Exact Schur-complement inverse downdate removing row/col pos_drop.
        pivot = float(diag_inv[pos_drop])
        col = inv_h[:, pos_drop].copy()
        alpha_drop = float(alpha[pos_drop])

        keep_local = np.ones(len(active), dtype=bool)
        keep_local[pos_drop] = False

        inv_h = inv_h[np.ix_(keep_local, keep_local)] - np.outer(col[keep_local], col[keep_local]) / pivot
        inv_h = 0.5 * (inv_h + inv_h.T)
        alpha = alpha[keep_local] - col[keep_local] * (alpha_drop / pivot)
        del active[pos_drop]

        # Re-solve cleanly every 16 drops to suppress accumulated FP64 roundoff.
        if len(active) % 16 == 0 and len(active) > target_experts:
            act_arr = np.asarray(active, dtype=np.int64)
            inv_h = np.linalg.inv(h_full[np.ix_(act_arr, act_arr)])
            alpha = inv_h @ b_full[act_arr]

    # Step 4: Swap refinement minimizing exact ridge-compensated objective J(S).
    kept_set = set(active)
    current_arr = np.asarray(sorted(kept_set), dtype=np.int64)

    def _objective(idx_arr: np.ndarray) -> float:
        h_ss = h_full[np.ix_(idx_arr, idx_arr)]
        b_s = b_full[idx_arr]
        try:
            sol = np.linalg.solve(h_ss, b_s)
        except np.linalg.LinAlgError:
            sol, *_ = np.linalg.lstsq(h_ss, b_s, rcond=None)
        # Higher b_S^T H_{S,S}^{-1} b_S => lower reconstruction error.
        return -float(b_s @ sol)

    best_obj = _objective(current_arr)
    for _ in range(max_swap_passes):
        drop_arr = np.asarray([e for e in range(num_experts) if e not in kept_set], dtype=np.int64)
        if drop_arr.size == 0:
            break
        # Rank weakest kept experts (smallest OBD deletion cost) and strongest dropped
        # experts (largest squared correlation with current residual r = G (beta - 1)).
        h_ss = h_full[np.ix_(current_arr, current_arr)]
        inv_ss = np.linalg.inv(h_ss)
        alpha_cur = inv_ss @ b_full[current_arr]
        weak_order = np.argsort((alpha_cur * alpha_cur) / np.maximum(np.diag(inv_ss), 1e-24))
        weak_pool = current_arr[weak_order[: min(swap_candidate_pool, current_arr.size)]]

        beta = np.zeros(num_experts, dtype=np.float64)
        beta[current_arr] = alpha_cur
        grad_mag = np.abs(gram[drop_arr] @ (beta - ones) - lambda_eff)
        strong_order = np.argsort(-grad_mag)
        strong_pool = drop_arr[strong_order[: min(swap_candidate_pool, drop_arr.size)]]

        improved = False
        best_pair: Optional[Tuple[int, int]] = None
        best_swap_obj = best_obj - 1e-10 * max(1.0, total_energy)

        for swap_out in weak_pool:
            base_kept = current_arr[current_arr != swap_out]
            for swap_in in strong_pool:
                cand = np.append(base_kept, swap_in)
                cand_obj = _objective(cand)
                if cand_obj < best_swap_obj:
                    best_swap_obj = cand_obj
                    best_pair = (int(swap_out), int(swap_in))
                    improved = True

        if not improved or best_pair is None:
            break
        out_idx, in_idx = best_pair
        kept_set.remove(out_idx)
        kept_set.add(in_idx)
        current_arr = np.asarray(sorted(kept_set), dtype=np.int64)
        best_obj = best_swap_obj

    return sorted(int(idx) for idx in current_arr)


def solve_layer_pruning(
    stats: LayerProfileStats,
    target_experts: int,
    method: str = "maple_v2_ridge",
    pass_weights: Optional[np.ndarray] = None,
    normalize_passes: bool = True,
    ridge_lambda: float = 1e-3,
    alpha_min: float = 0.70,
    alpha_max: float = 1.40,
    max_swap_passes: int = 3,
) -> PruningResult:
    """Solve expert subset selection and optional ridge compensation for one layer."""
    stats.validate()
    if not (1 <= target_experts <= stats.num_experts):
        raise ValueError(
            f"Layer {stats.layer_idx}: target_experts={target_experts} outside [1, {stats.num_experts}]"
        )

    # Step 1: Build normalized symmetric FP64 combined Gram matrix for evaluation and Gram solvers.
    gram, total_energy = build_normalized_gram(
        stats,
        pass_weights=pass_weights,
        normalize_passes=normalize_passes,
    )

    # Step 2: Select kept expert subset according to the requested method.
    if method in ("freq", "reap_mean", "reap_mass", "la_reap_mean", "la_reap_mass", "la_reap_hybrid"):
        keep_indices = _score_baseline_indices(stats, method, target_experts)
    elif method == "maple_v2_gram":
        keep_indices = _solve_gram_uncompensated(
            gram,
            total_energy,
            target_experts,
            max_swap_passes=max(4, max_swap_passes),
        )
    elif method == "maple_v2_ridge":
        keep_indices = _solve_gram_ridge_obd(
            gram,
            total_energy,
            target_experts,
            ridge_lambda=ridge_lambda,
            max_swap_passes=max_swap_passes,
        )
    else:
        raise ValueError(f"Unsupported pruning method: {method}")

    keep_arr = np.asarray(keep_indices, dtype=np.int64)
    err_raw = evaluate_subset_error(gram, total_energy, keep_arr, alpha_scales=None)

    # Step 3: Compute closed-form Ridge scaling compensation only for ridge method.
    if method == "maple_v2_ridge":
        alpha_arr = compute_ridge_alphas(
            gram,
            keep_arr,
            ridge_lambda=ridge_lambda,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
        )
    else:
        alpha_arr = np.ones(keep_arr.size, dtype=np.float64)

    err_comp = evaluate_subset_error(gram, total_energy, keep_arr, alpha_scales=alpha_arr)
    mean_max_cos = _mean_max_cosine(gram, keep_arr)

    return PruningResult(
        layer_idx=stats.layer_idx,
        method=method,
        keep_indices=keep_indices,
        alpha_scales=[round(float(val), 6) for val in alpha_arr],
        relative_error_raw=float(err_raw),
        relative_error_comp=float(err_comp),
        total_energy=float(total_energy),
        dropped_mean_max_cosine=float(mean_max_cos),
    )


def save_layer_stats_npz(stats_list: List[LayerProfileStats], out_path: str) -> None:
    """Persist all layer profile stats compactly into a single compressed .npz file."""
    payload: Dict[str, np.ndarray] = {
        "num_layers": np.asarray([len(stats_list)], dtype=np.int64),
        "layer_indices": np.asarray([item.layer_idx for item in stats_list], dtype=np.int64),
    }
    for item in stats_list:
        prefix = f"L{item.layer_idx}"
        payload[f"{prefix}_gram"] = item.gram.astype(np.float64)
        payload[f"{prefix}_counts"] = item.counts.astype(np.float64)
        payload[f"{prefix}_gate_sum"] = item.gate_sum.astype(np.float64)
        payload[f"{prefix}_reap_mass"] = item.reap_mass.astype(np.float64)
        payload[f"{prefix}_target_energy"] = item.target_energy.astype(np.float64)
        if item.norm2_sum is not None:
            payload[f"{prefix}_norm2_sum"] = item.norm2_sum.astype(np.float64)
    np.savez_compressed(out_path, **payload)


def load_layer_stats_npz(in_path: str) -> List[LayerProfileStats]:
    """Load layer profile stats saved by save_layer_stats_npz."""
    data = np.load(in_path)
    layer_indices = [int(idx) for idx in data["layer_indices"]]
    results: List[LayerProfileStats] = []
    for layer_idx in layer_indices:
        prefix = f"L{layer_idx}"
        gram = data[f"{prefix}_gram"].astype(np.float64)
        num_passes, num_experts, _ = gram.shape
        norm2_key = f"{prefix}_norm2_sum"
        stats = LayerProfileStats(
            layer_idx=layer_idx,
            num_passes=num_passes,
            num_experts=num_experts,
            gram=gram,
            counts=data[f"{prefix}_counts"].astype(np.float64),
            gate_sum=data[f"{prefix}_gate_sum"].astype(np.float64),
            reap_mass=data[f"{prefix}_reap_mass"].astype(np.float64),
            target_energy=data[f"{prefix}_target_energy"].astype(np.float64),
            norm2_sum=data[norm2_key].astype(np.float64) if norm2_key in data else None,
        )
        stats.validate()
        results.append(stats)
    return results
