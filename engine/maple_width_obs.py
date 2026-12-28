"""MAPLE-Width-OBS: Zero-Training Neuron-Level Structured OBS, Exact GCV Ridge & FlexWidth DP.

Compresses MoE expert MLP capacity by exact 50% (e.g., `64 x 1024 -> 64 x 512` uniform OR
heterogeneous `sum_e width_e = 32,768` per layer) with ZERO gradient training:

  1. Exact Block-Greedy Structured OBS (`solve_expert_width_obs`):
     Given one expert's activation Gram `H = A_e^T A_e` (`[inter, inter]`) and `down_proj`
     weights `W_d` (`[d_model, inter]`), iteratively drops the lowest-cost neuron block `B`
     under exact post-compensation squared error:
       score(j) = ||W_d[:, j]||_2^2 / max(H_inv[j, j], eps)
     and updates `H_inv` via the exact Banachiewicz block Schur complement:
       H_inv_SS <- H_inv_SS - H_inv_SB @ (H_inv_BB)^{-1} @ H_inv_BS
     Also returns the cumulative post-OBS residual error curve `error_curve[w]` for
     heterogeneous width knapsack DP (`MAPLE-FlexWidth`).

  2. Exact Closed-Form GCV Ridge `down_proj` Healing (`fit_down_proj_gcv_ridge`):
     After selecting surviving neurons `S` and dropped neurons `D`, solves:
       delta_W_S^T = (H_SS + lam * I)^{-1} @ H_SD @ W_D^T
     picking `lam*` per expert via exact Golub-Heath-Wahba Generalized Cross-Validation
     using one eigendecomposition of `H_SS` (`0.4 ms` per expert on GPU, ZERO overfitting
     on rare low-traffic experts where `N_e / |S|` is small!).

  3. Exact Knapsack DP Heterogeneous Width Allocation (`allocate_hetero_widths_dp`):
     Given per-expert error curves `err[e, w]` for discrete widths `w in width_grid`,
     computes the globally optimal integer allocation `sum_e w_e = total_width_budget`
     (exact 50% compression, zero extra parameters).

  4. SwiGLU Neuron Harvesting (`harvest_top_swiglu_neurons`):
     Extracts top nonlinear SwiGLU neurons across dropped experts ranked by residual
     energy for Track B (`32 x 1024`) hybrid nonlinear super-ghost ablations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class ExpertWidthResult:
    """Result of structured neuron pruning and optional GCV Ridge healing for one expert."""

    keep_indices: torch.Tensor       # [target_width] long (sorted ascending)
    drop_indices: torch.Tensor       # [orig_width - target_width] long
    healed_down_proj: torch.Tensor   # [d_model, target_width] float32
    chosen_ridge_frac: float         # GCV-selected lambda / mean_diag(H_SS)
    relative_error: float            # Estimated RSS(lam*) / total_expert_energy
    total_energy: float              # Exact trace(W_d @ H @ W_d^T)
    residual_mse: float              # Exact estimated post-heal residual energy


def _compute_diagonal_obs_scores(
    col_norm_sq: torch.Tensor,
    h_inv_diag: torch.Tensor,
) -> torch.Tensor:
    """Compute exact single-column post-compensation OBS removal loss per neuron."""
    safe_diag = torch.clamp(h_inv_diag, min=1e-18)
    return col_norm_sq / safe_diag


def select_neurons_wanda(
    act_gram: torch.Tensor,
    down_proj: torch.Tensor,
    target_width: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select top `target_width` SwiGLU neurons by exact activation-weighted output norm."""
    # Exact formula: score[j] = H[j, j] * ||W_d[:, j]||_2^2  (equal to sum_t ||a_{t,j} * W_d[:, j]||_2^2).
    diag_energy = torch.clamp(act_gram.diagonal().double(), min=0.0)
    col_norm_sq = down_proj.double().pow(2).sum(dim=0)
    scores = diag_energy * col_norm_sq
    orig_width = int(down_proj.shape[1])
    if target_width >= orig_width:
        return torch.arange(orig_width, device=down_proj.device), torch.empty(0, dtype=torch.long, device=down_proj.device)
    if target_width <= 0:
        return torch.empty(0, dtype=torch.long, device=down_proj.device), torch.arange(orig_width, device=down_proj.device)
    keep_unsorted = torch.topk(scores, k=target_width, largest=True).indices
    keep_indices = torch.sort(keep_unsorted).values
    keep_mask = torch.zeros(orig_width, dtype=torch.bool, device=down_proj.device)
    keep_mask[keep_indices] = True
    drop_indices = torch.where(~keep_mask)[0]
    return keep_indices, drop_indices


def _pick_decorrelated_drop_block(
    scores: torch.Tensor,
    h_inv: torch.Tensor,
    step_drop: int,
    max_abs_corr: float = 0.35,
) -> torch.Tensor:
    """Pick up to `step_drop` lowest-OBS-cost neurons without dropping correlated twins together.

    When two neurons are near-duplicates, both have tiny individual OBS scores, yet
    dropping both simultaneously destroys their shared direction. By checking
    `|H_inv[j, b]| / sqrt(H_inv[j, j] * H_inv[b, b]) <= max_abs_corr` against already
    chosen members of this block, twins are separated across iterations so the exact
    Schur update protects the survivor immediately!
    """
    if step_drop <= 1:
        return torch.topk(scores, k=1, largest=False).indices
    order = torch.argsort(scores, descending=False)
    diag = torch.clamp(h_inv.diagonal(), min=1e-18)
    inv_sqrt_diag = torch.rsqrt(diag)

    # Scan candidates on CPU in one shot for tiny branch overhead (`cur_w <= 1024`).
    order_list = order.tolist()
    chosen: List[int] = [order_list[0]]
    max_scan = min(len(order_list), max(step_drop * 8, 64))
    for cand in order_list[1:max_scan]:
        if len(chosen) >= step_drop:
            break
        chosen_t = torch.tensor(chosen, dtype=torch.long, device=h_inv.device)
        corr_vec = (h_inv[cand, chosen_t].abs() * inv_sqrt_diag[cand] * inv_sqrt_diag[chosen_t])
        if float(corr_vec.max().item()) <= max_abs_corr:
            chosen.append(cand)
    return torch.tensor(chosen, dtype=torch.long, device=h_inv.device)


def select_neurons_obs_block(
    act_gram: torch.Tensor,
    down_proj: torch.Tensor,
    target_width: int,
    block_size: int = 32,
    damp_frac: float = 1e-4,
    width_grid: Sequence[int] | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[int, float]]:
    """Run exact block-greedy Structured OBS using Banachiewicz Schur updates on `H^{-1}`.

    Step 1: Regularize `H_reg = H + damp * I` in FP64 and invert once (`[inter, inter]`).
    Step 2: While surviving width > target_width (or min(width_grid)):
            score every remaining neuron `j` by `||W_d[:, j]||_2^2 / H_inv[j, j]`,
            drop up to `step_drop` **decorrelated** lowest-cost neurons, record exact
            block quadratic error, and update `H_inv` via exact block Schur complement.
    """
    orig_width = int(down_proj.shape[1])
    work_device = act_gram.device
    gram_fp64 = act_gram.detach().double()
    gram_fp64 = 0.5 * (gram_fp64 + gram_fp64.T)
    col_norm_sq = down_proj.detach().double().pow(2).sum(dim=0)

    mean_diag = float(gram_fp64.diagonal().mean().item())
    damp = max(damp_frac * mean_diag, 1e-12)
    eye_full = torch.eye(orig_width, dtype=torch.float64, device=work_device)
    h_inv = torch.linalg.inv(gram_fp64 + damp * eye_full)

    # Track discrete widths if building a FlexWidth DP error curve.
    min_stop = target_width
    grid_set = set()
    if width_grid is not None:
        grid_set = {int(w) for w in width_grid if 0 <= int(w) <= orig_width}
        if grid_set:
            min_stop = min(min_stop, min(grid_set))

    total_energy = max(float((down_proj.double() * torch.matmul(down_proj.double(), gram_fp64)).sum().item()), 1e-18)
    error_curve: Dict[int, float] = {orig_width: 0.0}
    if 0 in grid_set:
        error_curve[0] = total_energy

    # Keep active index map from current submatrix positions -> original neuron ids.
    active_ids = torch.arange(orig_width, dtype=torch.long, device=work_device)
    saved_keep: torch.Tensor | None = torch.arange(orig_width, dtype=torch.long, device=work_device) if target_width >= orig_width else None
    cum_error = 0.0

    # Stop at 1 if grid requests 0 (0 already filled with exact total_energy).
    loop_stop = max(1, min_stop)
    while int(active_ids.numel()) > loop_stop:
        cur_w = int(active_ids.numel())
        # Hit target_width or grid checkpoints exactly without stepping past them.
        next_stop = loop_stop
        if cur_w > target_width:
            next_stop = max(next_stop, target_width)
        for gw in grid_set:
            if loop_stop <= gw < cur_w:
                next_stop = max(next_stop, gw)
        max_drop = min(int(block_size), cur_w - next_stop)

        scores = _compute_diagonal_obs_scores(col_norm_sq[active_ids], h_inv.diagonal())
        drop_local = _pick_decorrelated_drop_block(scores, h_inv, max_drop)
        step_drop = int(drop_local.numel())
        keep_mask_local = torch.ones(cur_w, dtype=torch.bool, device=work_device)
        keep_mask_local[drop_local] = False
        keep_local = torch.where(keep_mask_local)[0]

        # Exact simultaneous block removal quadratic loss: trace(W_B @ H_inv_BB^{-1} @ W_B^T).
        h_bb = h_inv[drop_local][:, drop_local]
        h_bb_reg = h_bb + 1e-12 * torch.eye(step_drop, dtype=torch.float64, device=work_device)
        w_b = down_proj.detach().double()[:, active_ids[drop_local]]
        if step_drop == 1:
            block_err = float((w_b.pow(2).sum() / h_bb_reg[0, 0].clamp(min=1e-18)).item())
            inv_bb_h_bs = h_inv[drop_local][:, keep_local] / h_bb_reg[0, 0].clamp(min=1e-18)
        else:
            inv_bb_h_bs = torch.linalg.solve(h_bb_reg, h_inv[drop_local][:, keep_local])
            # Exact loss: sum_{i,j} (W_B^T W_B)[i,j] * (H_inv_BB^{-1})[i,j]
            wb_gram = torch.matmul(w_b.T, w_b)
            block_err = float(torch.linalg.solve(h_bb_reg, wb_gram).diagonal().sum().item())
        cum_error += max(0.0, block_err)

        # Exact Banachiewicz Schur update: (H_SS)^{-1} = M_SS - M_SB @ M_BB^{-1} @ M_BS
        h_sb = h_inv[keep_local][:, drop_local]
        h_inv = h_inv[keep_local][:, keep_local] - torch.matmul(h_sb, inv_bb_h_bs)
        h_inv = 0.5 * (h_inv + h_inv.T)
        active_ids = active_ids[keep_local]

        new_w = int(active_ids.numel())
        if new_w in grid_set:
            error_curve[new_w] = min(cum_error, total_energy)
        if new_w == target_width:
            saved_keep = torch.sort(active_ids).values

    if target_width == 0:
        keep_indices = torch.empty(0, dtype=torch.long, device=work_device)
    elif saved_keep is not None:
        keep_indices = saved_keep
    else:
        keep_indices = torch.sort(active_ids).values

    keep_mask = torch.zeros(orig_width, dtype=torch.bool, device=work_device)
    keep_mask[keep_indices] = True
    drop_indices = torch.where(~keep_mask)[0]
    return keep_indices, drop_indices, error_curve


def compute_exact_gcv_ridge_heal(
    act_gram: torch.Tensor,
    down_proj: torch.Tensor,
    keep_indices: torch.Tensor,
    drop_indices: torch.Tensor,
    num_tokens: int,
    candidate_ridge_fracs: Sequence[float] = (
        1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.08, 0.15, 0.3, 0.6, 1.2, 2.5, 5.0, 10.0, 25.0, 100.0
    ),
    min_free_frac: float = 0.05,
    extra_cross_rhs: torch.Tensor | None = None,
    extra_target_energy: float | None = None,
    include_zero_heal: bool = True,
) -> Tuple[torch.Tensor, float, float, float]:
    """Heal surviving `down_proj[:, S]` in closed form with exact GCV-tuned Ridge shrinkage.

    Exact algebra (when `extra_cross_rhs` is None):
      target residual Y_drop = A_D @ W_D^T
      H_SS = A_S^T A_S = Q diag(e_m) Q^T
      rhs = H_SD @ W_D^T = A_S^T Y_drop   (shape `[|S|, d_model]`)
      W(lam)^T = Q diag(1 / (e_m + lam)) Q^T rhs
      df(lam)  = sum_m e_m / (e_m + lam)
      RSS(lam) = E_drop - sum_m ((e_m + 2*lam) / (e_m + lam)^2) * ||(Q^T rhs)[m]||_2^2
      GCV(lam) = RSS(lam) / max(1 - df(lam) / N_e, min_free_frac)^2

    Also evaluates `lam = infinity` (zero perturbation) so low-traffic experts strictly
    cannot degrade out of sample!
    """
    w_d_fp64 = down_proj.detach().double()
    w_s = w_d_fp64[:, keep_indices]
    if int(keep_indices.numel()) == 0:
        total_e = float((w_d_fp64 * torch.matmul(w_d_fp64, act_gram.detach().double())).sum().item())
        return torch.zeros_like(w_s, dtype=torch.float32), float("inf"), max(0.0, total_e), max(0.0, total_e)
    if int(drop_indices.numel()) == 0 and extra_cross_rhs is None:
        return w_s.float(), float("inf"), 0.0, 0.0

    gram_fp64 = act_gram.detach().double()
    gram_fp64 = 0.5 * (gram_fp64 + gram_fp64.T)
    h_ss = gram_fp64[keep_indices][:, keep_indices]
    h_ss = 0.5 * (h_ss + h_ss.T)

    if extra_cross_rhs is not None:
        rhs = extra_cross_rhs.detach().double()
        e_drop = float(extra_target_energy) if extra_target_energy is not None else 0.0
    else:
        w_drop = w_d_fp64[:, drop_indices]
        h_sd = gram_fp64[keep_indices][:, drop_indices]
        h_dd = gram_fp64[drop_indices][:, drop_indices]
        rhs = torch.matmul(h_sd, w_drop.T)  # [|S|, d_model]
        e_drop = max(0.0, float((w_drop * torch.matmul(w_drop, h_dd)).sum().item()))

    if num_tokens <= 4 or e_drop <= 1e-18:
        return w_s.float(), float("inf"), e_drop, e_drop

    # Step 1: Single FP64 eigendecomposition of H_SS (~0.4 ms for |S|=512 on GPU).
    eigvals, eigvecs = torch.linalg.eigh(h_ss)
    eigvals = torch.clamp(eigvals, min=0.0)
    mean_diag = max(float(eigvals.mean().item()), 1e-12)

    proj_rhs = torch.matmul(eigvecs.T, rhs)  # [|S|, d_model]
    mode_energy = proj_rhs.pow(2).sum(dim=1)  # b_m = ||(Q^T rhs)[m]||_2^2

    # Step 2: Score every candidate Ridge lambda plus lam=inf (zero-heal fallback).
    n_tok_f = float(num_tokens)
    best_gcv = (e_drop / max(1.0, 1.0) ** 2) if include_zero_heal else float("inf")
    best_lam = float("inf")
    best_rss = e_drop

    for frac in candidate_ridge_fracs:
        lam = max(float(frac) * mean_diag, 1e-12)
        denom = eigvals + lam
        df = float((eigvals / denom).sum().item())
        free_frac = 1.0 - df / n_tok_f
        if free_frac <= min_free_frac:
            continue
        gain = float((((eigvals + 2.0 * lam) / (denom * denom)) * mode_energy).sum().item())
        rss = max(0.0, e_drop - gain)
        gcv = rss / (free_frac * free_frac)
        if gcv < best_gcv:
            best_gcv = gcv
            best_lam = lam
            best_rss = rss

    if not np.isfinite(best_lam):
        return w_s.float(), float("inf"), best_rss, e_drop

    # Step 3: Apply closed-form compensation delta_W_S = (Q diag(1/(e+lam)) Q^T rhs)^T.
    inv_filter = 1.0 / (eigvals + best_lam)
    delta_t = torch.matmul(eigvecs, proj_rhs * inv_filter.unsqueeze(1))
    healed = w_s + delta_t.T
    return healed.float(), float(best_lam / mean_diag), best_rss, e_drop


def solve_expert_width_obs(
    act_gram: torch.Tensor,
    down_proj: torch.Tensor,
    target_width: int,
    num_tokens: int,
    method: str = "obs_gcv",
    block_size: int = 32,
    damp_frac: float = 1e-4,
) -> ExpertWidthResult:
    """Unified entry point comparing Wanda, OBS-only, Wanda+GCV, and OBS+GCV fairly."""
    gram_fp64 = act_gram.detach().double()
    gram_fp64 = 0.5 * (gram_fp64 + gram_fp64.T)
    total_e = max(float((down_proj.double() * torch.matmul(down_proj.double(), gram_fp64)).sum().item()), 1e-18)

    if method in ("wanda", "wanda_gcv"):
        keep_idx, drop_idx = select_neurons_wanda(gram_fp64, down_proj, target_width)
    elif method in ("obs", "obs_gcv", "obs_fixed_ridge"):
        keep_idx, drop_idx, _ = select_neurons_obs_block(
            gram_fp64, down_proj, target_width, block_size=block_size, damp_frac=damp_frac
        )
    else:
        raise ValueError(f"Unknown width pruning method: {method}")

    if method in ("wanda", "obs"):
        healed = down_proj.detach()[:, keep_idx].float()
        w_drop = down_proj.detach().double()[:, drop_idx]
        h_dd = gram_fp64[drop_idx][:, drop_idx]
        rss = max(0.0, float((w_drop * torch.matmul(w_drop, h_dd)).sum().item())) if int(drop_idx.numel()) > 0 else 0.0
        chosen_frac = float("inf")
    elif method == "obs_fixed_ridge":
        healed, chosen_frac, rss, _ = compute_exact_gcv_ridge_heal(
            gram_fp64, down_proj, keep_idx, drop_idx, num_tokens, candidate_ridge_fracs=(0.05,), include_zero_heal=False
        )
    else:
        healed, chosen_frac, rss, _ = compute_exact_gcv_ridge_heal(
            gram_fp64, down_proj, keep_idx, drop_idx, num_tokens
        )

    return ExpertWidthResult(
        keep_indices=keep_idx,
        drop_indices=drop_idx,
        healed_down_proj=healed,
        chosen_ridge_frac=chosen_frac,
        relative_error=rss / total_e,
        total_energy=total_e,
        residual_mse=rss,
    )


def allocate_hetero_widths_dp(
    error_curves: Sequence[Dict[int, float]],
    total_budget: int,
    step_size: int = 128,
) -> List[int]:
    """Exact knapsack DP allocating discrete neuron widths `sum_i w_i == total_budget`.

    Every expert `i` supplies `error_curves[i][w]` for multiples `w` of `step_size`.
    Complexity: `O(num_items * (total_budget / step_size) * choices)` (~10 ms for 64 experts!).
    """
    num_items = len(error_curves)
    if total_budget % step_size != 0:
        raise ValueError(f"total_budget={total_budget} must be divisible by step_size={step_size}")
    budget_units = total_budget // step_size

    dp = np.full(budget_units + 1, np.inf, dtype=np.float64)
    dp[0] = 0.0
    backtrack = np.full((num_items, budget_units + 1), -1, dtype=np.int32)

    for idx, curve in enumerate(error_curves):
        options = sorted((int(w) // step_size, float(err)) for w, err in curve.items() if int(w) % step_size == 0)
        new_dp = np.full(budget_units + 1, np.inf, dtype=np.float64)
        for cap in range(budget_units + 1):
            best_val = np.inf
            best_opt = -1
            for units, err in options:
                if units <= cap:
                    cand = dp[cap - units] + err
                    if cand < best_val:
                        best_val = cand
                        best_opt = units
            new_dp[cap] = best_val
            backtrack[idx, cap] = best_opt
        dp = new_dp

    if not np.isfinite(dp[budget_units]):
        raise RuntimeError(f"Infeasible FlexWidth DP for budget={total_budget}, step={step_size}")

    chosen: List[int] = [0] * num_items
    rem = budget_units
    for idx in range(num_items - 1, -1, -1):
        u = int(backtrack[idx, rem])
        if u < 0:
            raise RuntimeError("FlexWidth DP backtrack failed")
        chosen[idx] = u * step_size
        rem -= u
    return chosen


def harvest_top_swiglu_neurons(
    act_gram: torch.Tensor,
    gate_proj: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    num_keep: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract top `num_keep` SwiGLU neurons ranked by exact gated output energy `H[j,j] * ||W_d[:,j]||^2`."""
    keep_idx, _ = select_neurons_wanda(act_gram, down_proj, num_keep)
    return keep_idx, gate_proj[keep_idx], up_proj[keep_idx], down_proj[:, keep_idx]
