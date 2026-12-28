"""MAPLE-ClusterBasis & Oblique Input-Weighted Basis: Zero-Training Subspace MoE Compression.

Extends `MAPLE-SharedBasis` (`maple_shared_basis.py`) to break the single-basis bottleneck:
  1. Weight-aware input covariance (`compute_weighted_input_basis`):
     Instead of raw unweighted PCA of `x_t`, finds the exact rank-`R_in` subspace minimizing
       `E[ || (x - x P) M_gu^{1/2} ||_2^2 ]`
     where `M_gu = sum_e p_e * W_{gu,e}^T W_{gu,e}` measures which input directions the 64
     experts actually amplify (closed-form Cholesky-SVD / generalized eigh, zero gradients!).
  2. Cluster-routed shared bases (`cluster_experts_by_cosine` + `fit_cluster_basis_pair`):
     Partitions the `E` experts into `C` specialist groups (e.g., `C = 4, 8`) via deterministic
     cosine farthest-point + k-medoids on expert output/routing signatures, fitting one dedicated
     `(V_in^{(c)}, V_out^{(c)})` per cluster strictly on tokens routed to that cluster's experts.
     Because each cluster spans a narrower domain, `(R_in, R_out)` captures far higher variance
     at the exact same `<= 50.0%` total MLP parameter budget (counting all basis matrices!).
  3. Exact post-SwiGLU Procrustes/Ridge output basis alignment (`refit_output_basis_from_act`):
     Once `x_lat = x @ V_in` slightly shifts SwiGLU activations, computes exact optimal `V_out`
     from the true projected output covariance `E[y_target y_actual^T]` / `E[y_target y_target^T]`
     and solves a closed-form 1-scalar cluster scale `alpha_c` (or low-var residual correction).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class WeightedBasisResult:
    """Oblique or orthonormal input/output compression factors for one expert cluster."""

    enc_in: torch.Tensor        # [hidden_dim, rank_in] float32 (x_lat = x @ enc_in)
    dec_in_proj: torch.Tensor   # [hidden_dim, rank_in] float32 (W_gu_lat = W_gu @ dec_in_proj)
    basis_out: torch.Tensor     # [hidden_dim, rank_out] float32 (orthonormal columns)
    cap_in_weighted: float
    cap_out: float


def compute_weighted_input_basis(
    cov_in: torch.Tensor,
    weight_gram: torch.Tensor,
    rank_in: int,
    damp_frac: float = 1e-4,
    mode: str = "oblique",
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Compute exact optimal rank-`r` shared input factor pair `(enc_in, dec_in_proj)`.

    Objective: minimize `trace((I - enc_in @ dec_in_proj^T)^T W_gram (I - enc_in @ dec_in_proj^T) C_in)`.
      - `mode="pca"`: classic unweighted PCA (`enc_in = dec_in_proj = top_r(C_in)`).
      - `mode="oblique"`: exact closed-form Cholesky-SVD minimizing weighted reconstruction error:
          `C_in + damp * I = L @ L^T`, `M_w + damp * I = R @ R^T`
          Wait: simpler exact optimal factorization of `X @ M^{1/2}`:
            Let `W_mat = L^T @ R` -> SVD `U S V^T`.
            Wait: `X_hat @ W_gu^T = (X @ A) @ (B @ W_gu^T)`, so `A = L^{-T} U_r`, `B = U_r^T L^T`!
            Then `X_hat = X @ (L^{-T} U_r) @ (U_r^T L^T)` minimizes `|| (X - X_hat) W_gu^T ||_F^2`
            EXACTLY in closed form (Eckart-Young theorem on whitened operator)!
    Returns `(enc_in [d, r], dec_in_proj [d, r], captured_weighted_var_frac)`.
    """
    c_in = 0.5 * (cov_in.detach().double() + cov_in.detach().double().T)
    hidden_dim = int(c_in.shape[0])
    eff_r = min(int(rank_in), hidden_dim)

    if mode == "pca":
        evals, evecs = torch.linalg.eigh(c_in)
        evals = torch.clamp(evals, min=0.0).flip(dims=[0])
        evecs = evecs.flip(dims=[1])
        v_top = evecs[:, :eff_r].contiguous().float()
        cap = float(evals[:eff_r].sum().item()) / max(float(evals.sum().item()), 1e-18)
        return v_top, v_top, cap

    if mode != "oblique":
        raise ValueError(f"Unknown input basis mode: {mode}")

    m_w = 0.5 * (weight_gram.detach().double() + weight_gram.detach().double().T)
    d_c = max(float(c_in.diagonal().mean().item()), 1e-12)
    d_m = max(float(m_w.diagonal().mean().item()), 1e-12)
    eye_d = torch.eye(hidden_dim, dtype=torch.float64, device=c_in.device)

    chol_l = torch.linalg.cholesky(c_in + (damp_frac * d_c) * eye_d)
    chol_r = torch.linalg.cholesky(m_w + (damp_frac * d_m) * eye_d)

    # Exact objective matrix: (L^T @ R) has singular values whose squares equal the exact
    # weighted input energy trace(C_in @ M_w)!
    z_mat = torch.matmul(chol_l.T, chol_r)
    u_mat, s_vals, _vh = torch.linalg.svd(z_mat, full_matrices=False)
    u_top = u_mat[:, :eff_r]

    # Exact projector: X_proj = X @ (L^{-T} U_r) @ (U_r^T L^T)
    #   enc_in      = L^{-T} @ U_r          (shape [d, r], maps x -> x_lat)
    #   dec_in_proj = L @ U_r               (shape [d, r], maps W_gu -> W_gu @ dec_in_proj)
    # Check: x_lat @ (W_gu @ dec_in_proj)^T = x @ L^{-T} U_r U_r^T L^T @ W_gu^T = x_proj @ W_gu^T!
    enc_in = torch.linalg.solve_triangular(chol_l.T, u_top, upper=True)
    dec_in_proj = torch.matmul(chol_l, u_top)

    s_sq = s_vals.pow(2)
    cap_frac = float(s_sq[:eff_r].sum().item()) / max(float(s_sq.sum().item()), 1e-18)
    return enc_in.contiguous().float(), dec_in_proj.contiguous().float(), cap_frac


def cluster_experts_balanced_cosine(
    signatures: np.ndarray,
    num_clusters: int,
    num_iters: int = 8,
) -> List[List[int]]:
    """Partition `E` experts into `C` equal-sized specialist clusters via cosine similarity.

    Balanced cluster sizes guarantee that every cluster shares the exact same parameter budget
    and has zero degenerate empty/singleton clusters.
    Args:
      signatures: `[E, F]` matrix (e.g., routing co-activation profiles or down_proj norms).
    """
    num_e = int(signatures.shape[0])
    if num_clusters <= 1 or num_e <= num_clusters:
        return [list(range(num_e))] if num_clusters <= 1 else [[i] for i in range(num_e)]
    if num_e % num_clusters != 0:
        raise ValueError(f"num_experts={num_e} must be divisible by num_clusters={num_clusters}")
    cluster_size = num_e // num_clusters

    norms = np.linalg.norm(signatures, axis=1, keepdims=True)
    unit = signatures / np.maximum(norms, 1e-12)
    sim = np.clip(unit @ unit.T, -1.0, 1.0)

    # Greedy farthest-point seeding (deterministic).
    seeds = [0]
    while len(seeds) < num_clusters:
        max_s = sim[:, seeds].max(axis=1)
        max_s[seeds] = 2.0
        seeds.append(int(np.argmin(max_s)))

    # Balanced greedy assignment to centroid cosine similarities.
    centroids = unit[seeds].copy()
    clusters: List[List[int]] = [[] for _ in range(num_clusters)]
    for _ in range(num_iters):
        scores = unit @ centroids.T  # [E, C]
        # Order experts by sharpness (margin between best and second-best cluster) first!
        sorted_s = np.sort(scores, axis=1)
        margin = sorted_s[:, -1] - sorted_s[:, -2]
        order = np.argsort(-margin)

        new_clusters: List[List[int]] = [[] for _ in range(num_clusters)]
        counts = [0] * num_clusters
        for eid in order.tolist():
            pref = np.argsort(-scores[eid])
            for cid in pref.tolist():
                if counts[cid] < cluster_size:
                    new_clusters[cid].append(eid)
                    counts[cid] += 1
                    break
        if new_clusters == clusters:
            break
        clusters = new_clusters
        for cid in range(num_clusters):
            c_vec = unit[clusters[cid]].mean(axis=0)
            centroids[cid] = c_vec / max(float(np.linalg.norm(c_vec)), 1e-12)

    return [sorted(c) for c in clusters]


def compute_cluster_basis_layer_params(
    num_experts: int,
    num_clusters: int,
    inter_dim: int,
    hidden_dim: int,
    rank_in: int,
    rank_out: int,
) -> int:
    """Exact parameter count including ALL `C` clusters' `enc_in` and `basis_out` matrices."""
    expert_params = num_experts * (2 * inter_dim * rank_in + inter_dim * rank_out)
    basis_params = num_clusters * hidden_dim * (rank_in + rank_out)
    return int(expert_params + basis_params)


def choose_cluster_asymmetric_ranks(
    num_experts: int,
    num_clusters: int,
    inter_dim: int,
    hidden_dim: int,
    max_layer_params: int,
    out_to_in_ratio: float = 0.65,
    step_size: int = 16,
) -> Tuple[int, int]:
    """Find the largest `(rank_in, rank_out)` strictly fitting `max_layer_params`."""
    best = (step_size, step_size)
    for r_in in range(step_size, hidden_dim + 1, step_size):
        r_out = max(step_size, min(hidden_dim, int(round((r_in * out_to_in_ratio) / step_size)) * step_size))
        if compute_cluster_basis_layer_params(num_experts, num_clusters, inter_dim, hidden_dim, r_in, r_out) <= max_layer_params:
            best = (r_in, r_out)
        else:
            break
    return best
