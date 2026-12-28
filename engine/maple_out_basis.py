"""MAPLE-OutBasis: Asymmetric Post-SwiGLU Output-Subspace Folding + Extra Full Experts.

Why `MAPLE-SharedBasis` (`V_in` + `V_out`) collapsed (`WT2_1024 = 116-162`) while real
`OLMoE-1B-7B` output variance in `C4 65k` tokens hits `89.8%` at `R_out = 512` and
`94.6%` at `R_out = 1008` (L4):
  - Input subspace compression (`x -> x V_in`) runs BEFORE the multiplicative nonlinear
    `SiLU(x W_g) * (x W_u)` gate, so even 15-25% lost input variance explodes downstream.
  - Output subspace compression (`y -> (y V_out) V_out^T`) runs AFTER SwiGLU, so its
    residual error is purely additive and orthogonal to the dominant output subspace!

`MAPLE-OutBasis` keeps `gate_up_proj` 100% FULL (zero input distortion!), folds ONLY
`down_proj` into a shared orthonormal basis `V_out` (`[d, R_out]`, or `C` specialist
output bases!), and spends the reclaimed `15%-28%` MLP budget on **6 to 13 EXTRA FULL
nonlinear experts** (`K = 38..45` instead of `32`) OR **+19% wider SwiGLU experts**
(`64 x 611` instead of `64 x 512`), at **exact <= 50.00% total MLP parameters**
(counting `V_out` honestly, zero gradient training!).
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import torch


def compute_out_basis_params(
    num_experts_kept: int,
    inter_dim: int,
    hidden_dim: int,
    rank_out: int,
    num_clusters: int = 1,
) -> int:
    """Exact total layer MLP parameters with full `gate_up` + `V_out`-compressed `down_proj`."""
    gate_up_params = num_experts_kept * 2 * inter_dim * hidden_dim
    down_lat_params = num_experts_kept * inter_dim * rank_out
    basis_out_params = num_clusters * hidden_dim * rank_out
    return int(gate_up_params + down_lat_params + basis_out_params)


def choose_max_kept_experts_for_out_basis(
    num_experts_orig: int,
    inter_dim: int,
    hidden_dim: int,
    rank_out: int,
    max_layer_params: int,
    num_clusters: int = 1,
) -> int:
    """Return max integer `K <= num_experts_orig` fitting strictly inside `max_layer_params`."""
    best_k = 1
    for cand_k in range(1, num_experts_orig + 1):
        if compute_out_basis_params(cand_k, inter_dim, hidden_dim, rank_out, num_clusters) <= max_layer_params:
            best_k = cand_k
        else:
            break
    return best_k


def choose_max_width_for_out_basis(
    num_experts_kept: int,
    hidden_dim: int,
    rank_out: int,
    max_layer_params: int,
    num_clusters: int = 1,
    align: int = 1,
) -> int:
    """Return max expert intermediate width `W` fitting `max_layer_params` with all experts intact."""
    basis_params = num_clusters * hidden_dim * rank_out
    rem = max_layer_params - basis_params
    if rem <= 0:
        return 0
    per_neuron = num_experts_kept * (2 * hidden_dim + rank_out)
    raw_w = rem // per_neuron
    return int((raw_w // align) * align)


def fit_orthonormal_output_basis(
    cov_out: torch.Tensor,
    rank_out: int,
    consumer_gamma: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, float]:
    """Compute exact optimal rank-`rank_out` orthonormal output subspace `V_out` (`[d, r]`).

    If `consumer_gamma` is supplied, weights output covariance by `gamma` (preserving
    dimensions amplified by the downstream RMSNorm!) and returns an orthonormal basis
    in original residual-stream coordinates via reduced QR.
    """
    c_out = 0.5 * (cov_out.detach().double() + cov_out.detach().double().T)
    hidden_dim = int(c_out.shape[0])
    eff_r = min(int(rank_out), hidden_dim)
    if consumer_gamma is not None:
        g_vec = consumer_gamma.detach().double().clamp(min=1e-4)
        c_weighted = (g_vec[:, None] * c_out) * g_vec[None, :]
        c_weighted = 0.5 * (c_weighted + c_weighted.T)
        eigvals, eigvecs = torch.linalg.eigh(c_weighted)
        eigvals = torch.clamp(eigvals, min=0.0).flip(dims=[0])
        eigvecs = eigvecs.flip(dims=[1])
        v_raw = eigvecs[:, :eff_r] / g_vec[:, None]
        v_out, _r_mat = torch.linalg.qr(v_raw, mode="reduced")
    else:
        eigvals, eigvecs = torch.linalg.eigh(c_out)
        eigvals = torch.clamp(eigvals, min=0.0).flip(dims=[0])
        eigvecs = eigvecs.flip(dims=[1])
        v_out = eigvecs[:, :eff_r]
    cap_frac = float(eigvals[:eff_r].sum().item()) / max(float(eigvals.sum().item()), 1e-18)
    return v_out.contiguous().float(), cap_frac


def solve_layer_out_basis_budget_dp(
    layer_out_eigs: Sequence[np.ndarray],
    layer_sens_weights: Sequence[float],
    num_experts_orig: int,
    inter_dim: int,
    hidden_dim: int,
    total_budget_params: int,
    rank_candidates: Sequence[int] = (256, 384, 512, 768, 1024, 1536, 2048),
) -> List[int]:
    """Choose `rank_out[l]` per layer (when keeping a fixed `K` experts) maximizing variance/byte."""
    num_layers = len(layer_out_eigs)
    # Start every layer at minimum rank candidate.
    r_min = min(rank_candidates)
    r_idx = [0] * num_layers
    cands = sorted(int(r) for r in rank_candidates if int(r) <= hidden_dim)
    used = sum(compute_out_basis_params(num_experts_orig, inter_dim, hidden_dim, cands[0]) for _ in range(num_layers))
    if used > total_budget_params:
        raise ValueError(f"Minimum rank {r_min} exceeds budget {total_budget_params} (used={used})")

    tots = [max(float(ev.sum()), 1e-18) for ev in layer_out_eigs]
    while True:
        best_ratio = 0.0
        best_li = -1
        for li in range(num_layers):
            ci = r_idx[li]
            if ci + 1 >= len(cands):
                continue
            r_lo, r_hi = cands[ci], cands[ci + 1]
            delta_cost = compute_out_basis_params(num_experts_orig, inter_dim, hidden_dim, r_hi) - compute_out_basis_params(num_experts_orig, inter_dim, hidden_dim, r_lo)
            if used + delta_cost > total_budget_params:
                continue
            delta_var = float(layer_sens_weights[li]) * float(layer_out_eigs[li][r_lo:r_hi].sum()) / tots[li]
            ratio = delta_var / max(1.0, float(delta_cost))
            if ratio > best_ratio:
                best_ratio = ratio
                best_li = li
        if best_li < 0:
            break
        r_lo, r_hi = cands[r_idx[best_li]], cands[r_idx[best_li] + 1]
        used += compute_out_basis_params(num_experts_orig, inter_dim, hidden_dim, r_hi) - compute_out_basis_params(num_experts_orig, inter_dim, hidden_dim, r_lo)
        r_idx[best_li] += 1
    return [cands[i] for i in r_idx]
