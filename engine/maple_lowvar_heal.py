"""Ultra-Low-Variance Zero-Training Healing for Pruned SwiGLU Experts (`MAPLE-DiagScale` & `CrossSeq-CV`).

Why i.i.d. GCV Ridge on `[2048, 512]` `down_proj` can under-regularize on small autoregressive
calibration sets:
  - Autoregressive tokens inside one sequence are strongly correlated, so effective sample
    size `N_eff` can be 3x-5x smaller than raw token count `N_tok`.
  - Fitting `2048 * 512 = 1,048,576` weights per expert risks overfitting prose/OOD text
    when `mixed` calibration contains only ~5,000 prose tokens total.

Two mathematically safe zero-extra-byte remedies:
  1. `fit_per_neuron_diag_scale` (`MAPLE-DiagScale`, **512 scalars/expert = 2,048x fewer params!**):
     Solves the exact closed-form SPD linear system shrinking toward `s_j = 1.0`:
       min_{s in R^{|S|}} || A_S diag(s) W_S^T - A_full W_full^T ||_F^2 + lam * ||s - 1||_2^2
     Using Hadamard algebra:
       G = (A_S^T A_S) * (W_S^T W_S)
       b = diag( (A_S^T A_full) @ (W_full^T W_S) )
       s = (G + lam * I)^{-1} @ (b + lam * 1)
     Clamped cleanly to `[s_min, s_max]`, then folded straight into `down_proj[:, j] *= s_j`.

  2. `fit_down_proj_cross_seq_cv_ridge` (`MAPLE-CrossSeq-CV`):
     Takes **two disjoint sequence-group Gram/RHS folds** `(H_0, rhs_0, E_0)` and `(H_1, rhs_1, E_1)`
     so autoregressive correlation NEVER leaks across train/val! Evaluates exact out-of-sequence
     validation MSE for every candidate Ridge `lambda` (plus `lambda = inf` zero-heal fallback!)
     and picks the `lambda*` strictly minimizing TRUE unseen-sequence squared error.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
import torch


def fit_per_neuron_diag_scale(
    act_gram: torch.Tensor,
    down_proj: torch.Tensor,
    keep_indices: torch.Tensor,
    ridge_frac: float = 0.05,
    s_min: float = 0.40,
    s_max: float = 2.20,
) -> Tuple[torch.Tensor, float, float]:
    """Fit exact closed-form positive per-neuron scales `s_j` (`512` scalars vs `1M` matrix weights).

    Folds `s_j` into surviving columns `W_S[:, j] * s_j` (`+0` parameters at inference!).
    Returns `(scaled_down_proj [d, |S|], mean_scale, relative_residual_mse)`.
    """
    gram_fp64 = act_gram.detach().double()
    gram_fp64 = 0.5 * (gram_fp64 + gram_fp64.T)
    w_full = down_proj.detach().double()
    w_s = w_full[:, keep_indices]
    num_keep = int(keep_indices.numel())
    if num_keep == 0:
        total_e = max(float((w_full * torch.matmul(w_full, gram_fp64)).sum().item()), 1e-18)
        return torch.zeros_like(w_s, dtype=torch.float32), 1.0, 1.0

    # Exact formula:
    #   <a_i w_i, a_j w_j> = (A_S^T A_S)[i, j] * (W_S^T W_S)[i, j]
    #   <a_j w_j, y_full>  = sum_k (A_S^T A_full)[j, k] * (W_S^T W_full)[j, k]
    h_ss = gram_fp64[keep_indices][:, keep_indices]
    h_s_full = gram_fp64[keep_indices, :]
    w_ss = torch.matmul(w_s.T, w_s)
    w_s_full = torch.matmul(w_s.T, w_full)

    g_had = h_ss * w_ss
    g_had = 0.5 * (g_had + g_had.T)
    b_vec = (h_s_full * w_s_full).sum(dim=1)

    mean_diag = max(float(g_had.diagonal().mean().item()), 1e-12)
    lam = max(float(ridge_frac) * mean_diag, 1e-12)
    eye_k = torch.eye(num_keep, dtype=torch.float64, device=g_had.device)
    ones_k = torch.ones(num_keep, dtype=torch.float64, device=g_had.device)

    scales = torch.linalg.solve(g_had + lam * eye_k, b_vec + lam * ones_k)
    scales = torch.clamp(scales, min=s_min, max=s_max)

    # Compute exact post-scale relative MSE: (E_full - 2 s^T b + s^T G s) / E_full.
    total_e = max(float((w_full * torch.matmul(w_full, gram_fp64)).sum().item()), 1e-18)
    rss = max(0.0, total_e - 2.0 * float((scales * b_vec).sum().item()) + float(torch.matmul(scales, torch.matmul(g_had, scales)).item()))
    scaled_w = w_s * scales.unsqueeze(0)
    return scaled_w.float(), float(scales.mean().item()), rss / total_e


def fit_down_proj_cross_seq_cv_ridge(
    gram_fold0: torch.Tensor,
    gram_fold1: torch.Tensor,
    down_proj: torch.Tensor,
    keep_indices: torch.Tensor,
    drop_indices: torch.Tensor,
    candidate_ridge_fracs: Sequence[float] = (
        1e-3, 3e-3, 1e-2, 3e-2, 0.08, 0.15, 0.3, 0.6, 1.2, 2.5, 5.0, 10.0, 25.0, 100.0
    ),
) -> Tuple[torch.Tensor, float, float]:
    """Select Ridge `lambda*` by TRUE 2-fold **cross-sequence** out-of-sample squared error.

    Prevents autoregressive token correlation from fooling i.i.d. GCV. Evaluates `lam = inf`
    (zero perturbation) strictly alongside every candidate, then refits on `H_0 + H_1`
    using the winning `lambda*`.
    """
    w_full = down_proj.detach().double()
    w_s = w_full[:, keep_indices]
    if int(keep_indices.numel()) == 0 or int(drop_indices.numel()) == 0:
        return w_s.float(), float("inf"), 0.0

    w_drop = w_full[:, drop_indices]
    h0 = 0.5 * (gram_fold0.detach().double() + gram_fold0.detach().double().T)
    h1 = 0.5 * (gram_fold1.detach().double() + gram_fold1.detach().double().T)

    def _fold_parts(h_mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float]:
        h_ss = 0.5 * (h_mat[keep_indices][:, keep_indices] + h_mat[keep_indices][:, keep_indices].T)
        rhs = torch.matmul(h_mat[keep_indices][:, drop_indices], w_drop.T)
        h_dd = h_mat[drop_indices][:, drop_indices]
        energy = max(0.0, float((w_drop * torch.matmul(w_drop, h_dd)).sum().item()))
        return h_ss, rhs, energy

    s0, r0, e0 = _fold_parts(h0)
    s1, r1, e1 = _fold_parts(h1)
    best_oof = e0 + e1
    best_frac = float("inf")

    ev0, q0 = torch.linalg.eigh(s0)
    ev1, q1 = torch.linalg.eigh(s1)
    ev0 = torch.clamp(ev0, min=0.0)
    ev1 = torch.clamp(ev1, min=0.0)
    md0 = max(float(ev0.mean().item()), 1e-12)
    md1 = max(float(ev1.mean().item()), 1e-12)
    qr0 = torch.matmul(q0.T, r0)
    qr1 = torch.matmul(q1.T, r1)

    for frac in candidate_ridge_fracs:
        # Train fold 0 -> evaluate exact quadratic MSE on unseen sequence fold 1.
        lam0 = max(float(frac) * md0, 1e-12)
        d0_t = torch.matmul(q0, qr0 / (ev0 + lam0).unsqueeze(1))
        err_on_1 = e1 - 2.0 * float((d0_t * r1).sum().item()) + float((d0_t * torch.matmul(s1, d0_t)).sum().item())
        # Train fold 1 -> evaluate exact quadratic MSE on unseen sequence fold 0.
        lam1 = max(float(frac) * md1, 1e-12)
        d1_t = torch.matmul(q1, qr1 / (ev1 + lam1).unsqueeze(1))
        err_on_0 = e0 - 2.0 * float((d1_t * r0).sum().item()) + float((d1_t * torch.matmul(s0, d1_t)).sum().item())
        oof = err_on_0 + err_on_1
        if oof < best_oof:
            best_oof = oof
            best_frac = float(frac)

    if not np.isfinite(best_frac):
        return w_s.float(), float("inf"), 1.0

    # Refit on full combined Gram `H_0 + H_1` with CV-validated shrinkage `best_frac`.
    s_full = s0 + s1
    r_full = r0 + r1
    md_full = max(float(s_full.diagonal().mean().item()), 1e-12)
    lam_full = max(best_frac * md_full, 1e-12)
    eye_k = torch.eye(int(keep_indices.numel()), dtype=torch.float64, device=s_full.device)
    delta_t = torch.linalg.solve(s_full + lam_full * eye_k, r_full)
    healed = w_s + delta_t.T
    return healed.float(), best_frac, max(0.0, best_oof) / max(e0 + e1, 1e-18)
