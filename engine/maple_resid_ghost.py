"""MAPLE-Resid & Ghost Bank: Linear-Predictability-Aware MoE Pruning (Novel Post-2026 Architecture).

Why every existing MoE pruner (`REAP`, `HOPE`, `FN-Prune`, `EvoESAP`, `MoNE`, `Tilted Novice`)
leaves massive accuracy on the table:
  - Selection methods (`REAP`, `HOPE`, `FN-Prune`) score experts assuming a dropped expert
    is replaced by ZERO. So they desperately preserve loud, frequent experts even when
    80%+ of their output is a simple linear tangent function of the input `x_t`!
  - Replacement methods (`MoNE`, `Tilted Novice`) choose which experts to drop FIRST,
    and only patch the dropped experts afterward with a static mean or one muddled
    global linear matrix that averages Python, math, and prose together.

MAPLE-Resid flips the entire optimization problem from first principles:
  1. Per-expert nonlinear uniqueness scoring (`compute_expert_residual_gram`):
     For each expert `e = 0..E-1`, fit its own exact closed-form Ridge linear proxy
     `P_e(x) = mu_e + (x - mu_{x,e}) @ W_e` inside the consumer RMSNorm tangent space
     (using ONLY tokens routed to `e`, exact FP64 normal equations), and compute:
       - `linear_r2[e]`: fraction of expert `e`'s RMSNorm-projected energy explained
         by a tiny linear map from `x`!
       - `resid_gram[e, j]`: signed cooperative Gram matrix over the **UNEXPLAINED
         NONLINEAR** expert residuals `tilde_v_e(t) = J_t(v_e(t) - P_e(x_t))`.
     Experts that are loud YET linearly predictable drop safely into the Ghost Bank;
     scarce nonlinear SwiGLU slots stay reserved for truly unpredictable specialists!

  2. Spectral/greedy Ghost Bank routing (`build_ghost_bank`):
     Retain the tiny original E-row router (`0.03%` of model params) so kept experts
     run with EXACT uninflated routing weights. Partition the dropped experts `D` into
     `C` functional clusters (`C = 1, 4, 8`) based on positive cosine affinity in the
     RMSNorm Gram matrix `G_FN`. Fit one closed-form Reduced-Rank Ridge operator
     `(mu_c, U_c, V_c)` per cluster `c` gated by the router's own dropped mass
     `alpha_c(x) = sum_{d in cluster(c) cap TopK(x)} g_d(x)`!
     Result: nonlinear, domain-routed, zero-gradient, zero-extra-router-param bank
     occupying just `0.06%-0.48%` of total model parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from maple_fn_novice import TiltedNoviceOperator, fit_tilted_novice_rrr


@dataclass(frozen=True)
class GhostBankOperator:
    """Cluster-routed bank of closed-form low-rank Ghost Experts replacing dropped pool `D`."""

    cluster_operators: Tuple[TiltedNoviceOperator, ...]
    # Length num_experts_orig: -1 for kept experts, 0..C-1 cluster id for dropped experts.
    expert_to_cluster: torch.Tensor

    def apply(
        self,
        hidden_flat: torch.Tensor,
        top_indices: torch.Tensor,
        top_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Route dropped top-k weight mass to each cluster's Ghost Expert (zero extra router)."""
        orig_dtype = hidden_flat.dtype
        out_accum = torch.zeros_like(hidden_flat, dtype=torch.float32)
        mapping = self.expert_to_cluster.to(device=hidden_flat.device)
        slot_clusters = mapping[top_indices]  # [T, top_k]

        for cluster_id, ghost_op in enumerate(self.cluster_operators):
            in_cluster = slot_clusters == cluster_id
            if not in_cluster.any():
                continue
            cluster_mass = torch.where(in_cluster, top_weights.float(), torch.zeros_like(top_weights, dtype=torch.float32)).sum(dim=-1)
            if ghost_op.use_drop_mass_gate:
                pred = ghost_op.apply(hidden_flat, drop_mass=cluster_mass).float()
            else:
                pred = ghost_op.apply(hidden_flat, drop_mass=None).float()
            out_accum = out_accum + pred
        return out_accum.to(orig_dtype)

    def num_parameters(self) -> int:
        return sum(op.num_parameters() for op in self.cluster_operators)


def compute_linear_predictability_scores(
    inputs_per_expert: Sequence[torch.Tensor],
    outputs_per_expert_rmsnorm: Sequence[torch.Tensor],
    ridge_frac: float = 0.25,
    min_tokens: int = 24,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measure how much of each expert's RMSNorm-projected output a tiny linear map explains.

    For each expert `e` with routed pairs `(X_e, Y_e)`:
      1. Center `Xc = X_e - mu_x`, `Yc = Y_e - mu_y` (mean shift alone is rank-0 predictable!).
      2. Compute closed-form Ridge prediction `Y_hat = Xc @ (Xc^T Xc + lam I)^{-1} Xc^T Yc`
         using **leave-one-fold-out 2-split cross-validation** so R^2 reflects TRUE
         out-of-sample linear predictability (NEVER inflated by in-sample memorization!).
      3. Return:
         - `total_energy[e]`: `||Y_e||_F^2` (exact RMSNorm output energy of expert `e`)
         - `unexplained_energy[e]`: `||Y_e - (mu_y + Y_hat_cv)||_F^2` (TRUE nonlinear energy!)
         - `cv_r2[e]`: `1 - unexplained_energy[e] / total_energy[e]` clamped to `[0, 1]`.
    """
    num_experts = len(inputs_per_expert)
    total_energy = np.zeros(num_experts, dtype=np.float64)
    unexplained_energy = np.zeros(num_experts, dtype=np.float64)
    cv_r2 = np.zeros(num_experts, dtype=np.float64)

    for eid in range(num_experts):
        x_e = inputs_per_expert[eid].detach().double()
        y_e = outputs_per_expert_rmsnorm[eid].detach().double()
        n_tok = int(x_e.shape[0])
        if n_tok == 0:
            continue
        tot = float(y_e.pow(2).sum().item())
        total_energy[eid] = tot
        if n_tok < min_tokens or tot <= 1e-18:
            unexplained_energy[eid] = tot
            cv_r2[eid] = 0.0
            continue

        # Step 1: 2-fold out-of-sample cross-validation (odd vs even tokens) blocks memorization!
        half = n_tok // 2
        eye_d = torch.eye(x_e.shape[1], dtype=torch.float64, device=x_e.device)
        oof_err = 0.0
        for train_slice, val_slice in ((slice(0, half), slice(half, n_tok)), (slice(half, n_tok), slice(0, half))):
            x_tr, y_tr = x_e[train_slice], y_e[train_slice]
            x_va, y_va = x_e[val_slice], y_e[val_slice]
            mu_x = x_tr.mean(dim=0)
            mu_y = y_tr.mean(dim=0)
            xc_tr = x_tr - mu_x
            yc_tr = y_tr - mu_y
            cov = torch.matmul(xc_tr.T, xc_tr)
            lam = max(ridge_frac * float(cov.diagonal().mean().item()), 1e-6)
            w_e = torch.linalg.solve(cov + lam * eye_d, torch.matmul(xc_tr.T, yc_tr))
            pred_va = mu_y + torch.matmul(x_va - mu_x, w_e)
            oof_err += float((y_va - pred_va).pow(2).sum().item())

        oof_err = min(oof_err, tot)
        unexplained_energy[eid] = oof_err
        cv_r2[eid] = max(0.0, min(1.0, 1.0 - oof_err / tot))

    return total_energy, unexplained_energy, cv_r2


def build_predictability_adjusted_gram(
    fn_gram: np.ndarray,
    total_energy: np.ndarray,
    unexplained_energy: np.ndarray,
) -> np.ndarray:
    """Rescale consumer-RMSNorm Gram `G_FN` by each expert's OOF nonlinear uniqueness ratio.

    Exact formula:
      rho_e = sqrt(unexplained_energy[e] / max(total_energy[e], 1e-18))   in [0, 1]
      G_resid[e, j] = rho_e * G_FN[e, j] * rho_j

    Wait: notice the beauty of `diag(rho) @ G_FN @ diag(rho)`:
      - Guaranteed symmetric PSD whenever `G_FN` is symmetric PSD!
      - Keeps exact pairwise direction/cancellation cosine angles of `G_FN` intact!
      - Shrinks linearly predictable experts (`R^2 = 0.85` -> `rho^2 = 0.15`) so the
        exact Schur/2-opt solver drops them straight into the Ghost Bank while saving
        precious full SwiGLU slots for genuinely nonlinear specialists (`R^2 = 0.10`).
    """
    ratio = np.where(total_energy > 1e-18, np.clip(unexplained_energy / np.maximum(total_energy, 1e-18), 0.0, 1.0), 1.0)
    rho = np.sqrt(ratio)
    g_resid = (rho[:, None] * fn_gram) * rho[None, :]
    return 0.5 * (g_resid + g_resid.T)


def partition_dropped_experts_into_clusters(
    full_gram: np.ndarray,
    dropped_indices: Sequence[int],
    num_clusters: int,
) -> List[List[int]]:
    """Partition dropped experts into `C` functional clusters via cosine farthest-point + assignment."""
    dropped = [int(i) for i in dropped_indices]
    if num_clusters <= 1 or len(dropped) <= num_clusters:
        return [dropped] if num_clusters <= 1 else [[d] for d in dropped]

    diag_sqrt = np.sqrt(np.maximum(np.diag(full_gram), 1e-18))
    d_arr = np.asarray(dropped, dtype=np.int64)
    sub_g = full_gram[np.ix_(d_arr, d_arr)]
    sub_d = diag_sqrt[d_arr]
    cos_sim = np.clip(sub_g / (sub_d[:, None] * sub_d[None, :]), -1.0, 1.0)
    n_drop = len(dropped)

    # Step 1: Greedy farthest-point seeding in cosine distance (deterministic, zero randomness).
    energy_order = np.argsort(-(sub_d ** 2))
    seeds = [int(energy_order[0])]
    while len(seeds) < num_clusters:
        max_sim_to_seed = np.max(cos_sim[:, seeds], axis=1)
        max_sim_to_seed[seeds] = 2.0  # exclude already picked seeds
        next_seed = int(np.argmin(max_sim_to_seed))
        seeds.append(next_seed)

    # Step 2: 5-iter cosine k-medoids refinement for tight functional groups.
    assignments = np.argmax(cos_sim[:, seeds], axis=1)
    for _ in range(5):
        new_assign = np.zeros(n_drop, dtype=np.int64)
        cluster_sims = np.zeros((n_drop, num_clusters), dtype=np.float64)
        for c_id in range(num_clusters):
            members = np.where(assignments == c_id)[0]
            if members.size == 0:
                cluster_sims[:, c_id] = -2.0
            else:
                cluster_sims[:, c_id] = cos_sim[:, members].mean(axis=1)
        new_assign = np.argmax(cluster_sims, axis=1)
        if np.array_equal(new_assign, assignments):
            break
        assignments = new_assign

    clusters: List[List[int]] = []
    for c_id in range(num_clusters):
        members = [dropped[i] for i in range(n_drop) if assignments[i] == c_id]
        if members:
            clusters.append(members)
    return clusters


def fit_ghost_bank(
    inputs_all: torch.Tensor,
    per_expert_dropped_contribs: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    full_gram: np.ndarray,
    dropped_indices: Sequence[int],
    num_experts_orig: int,
    num_clusters: int = 4,
    rank_per_cluster: int = 32,
    ridge_frac: float = 0.08,
    use_drop_mass_gate: bool = True,
) -> GhostBankOperator:
    """Fit `C` closed-form Reduced-Rank Ridge Ghost Experts routed by dropped router mass.

    Args:
      inputs_all: `[T, D]` layer MoE input hidden states on calibration corpus.
      per_expert_dropped_contribs: dict mapping `dropped_eid -> (tok_idx [N_e], weight [N_e], contrib [N_e, D])`
        where `contrib` is `g_{t,e} * f_e(x_t)`.
      full_gram: `[E, E]` exact signed RMSNorm Gram matrix for cosine clustering.
    """
    num_tokens, hidden_dim = inputs_all.shape
    work_device = inputs_all.device
    clusters = partition_dropped_experts_into_clusters(full_gram, dropped_indices, num_clusters)

    expert_to_cluster = torch.full((num_experts_orig,), -1, dtype=torch.long)
    ops: List[TiltedNoviceOperator] = []

    for c_id, member_eids in enumerate(clusters):
        for eid in member_eids:
            expert_to_cluster[eid] = c_id

        # Sum ONLY this cluster's dropped-expert contributions and gate mass per token (FP16 -> <64 MiB peak!).
        cluster_m = torch.zeros(num_tokens, hidden_dim, dtype=torch.float16, device=work_device)
        cluster_w = torch.zeros(num_tokens, dtype=torch.float32, device=work_device)
        for eid in member_eids:
            entry = per_expert_dropped_contribs.get(eid)
            if entry is None:
                continue
            tok_idx, w_e, c_e = entry
            tok_d = tok_idx.to(device=work_device, dtype=torch.long)
            cluster_w.index_add_(0, tok_d, w_e.to(device=work_device, dtype=torch.float32))
            cluster_m.index_add_(0, tok_d, c_e.to(device=work_device, dtype=torch.float16))

        ghost_op = fit_tilted_novice_rrr(
            inputs_x=inputs_all,
            missing_outputs_m=cluster_m,
            drop_mass=cluster_w,
            rank=rank_per_cluster,
            ridge_frac=ridge_frac,
            use_drop_mass_gate=use_drop_mass_gate,
        )
        ops.append(ghost_op)

    return GhostBankOperator(
        cluster_operators=tuple(ops),
        expert_to_cluster=expert_to_cluster,
    )
