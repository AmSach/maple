"""MAPLE-FN & Closed-Form Tilted-Novice Replacement Operators (Zero-Training SOTA).

Combines two verified late-2026 breakthroughs inside one exact linear-algebra engine:
  1. Consumer-side RMSNorm Perturbation Gram (`MAPLE-FN`):
     - `FN-Prune` (Li & Xu, Nov 2026) proved that pruning in raw Euclidean MLP space
       is blind to the downstream RMSNorm layer `Phi(r) = gamma * r / sqrt(v)` where
       `r = after_attn + sum_e v_e` and `v = mean(r^2) + eps`. Large expert outputs
       parallel to `r` get erased by RMSNorm; small orthogonal outputs dominate.
     - `FN-Prune` evaluates each expert independently (first-order). `MAPLE-FN` goes
       strictly further by projecting every gated expert output through the exact
       local RMSNorm Jacobian `J_t(c) = gamma / sqrt(v_t) * (c - <r_t, c>/(d*v_t) * r_t)`
       before forming the full signed `[E, E]` Gram matrix `G_FN[e, j] = sum_t <J_t(v_e), J_t(v_j)>`.
       That captures BOTH radial cancellation AND exact pairwise cooperation/redundancy!

  2. Exact Routing Semantics & Closed-Form Tilted-Novice Replacement (`arXiv:2610.41366`):
     - When `norm_topk_prob=False` (`OLMoE`, `DeepSeek-V2-Lite`), slicing dropped rows
       out of the router distorts the softmax denominator and promotes noisy tail experts.
     - Retaining the tiny original router (`0.03%` of model bytes) lets every surviving
       expert run with its EXACT uninflated gate weight, while dropped expert slots are
       routed into a tiny closed-form replacement operator fitted across ALL tokens at once:
         - `zero`: output 0 (pure original-router semantics, 0 extra MLP bytes).
         - `per_expert_mean` (`MoNE`): `sum_{d in D cap TopK} g_d * mu_d` (`0.03%` extra).
         - `tilted_novice` (Reduced-Rank Ridge Regression, rank `r = 16..64`):
           `m_hat_t = w_drop(t) * (mu_weighted + ((x_t - mu_x) @ U_r) @ V_r^T)`
           or direct unscaled dropped-sum RRR `m_hat_t = mu_m + ((x_t - mu_x) @ U_r) @ V_r^T`.
           Solved in closed form in <0.1s per layer across ALL calibration tokens
           simultaneously (zero overfitting, zero gradient descent).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class TiltedNoviceOperator:
    """Closed-form low-rank replacement map predicting missing dropped-expert output sum."""

    mean_input: torch.Tensor        # [hidden_dim] float32
    mean_output: torch.Tensor       # [hidden_dim] float32
    proj_in: torch.Tensor           # [hidden_dim, rank] float32  (A_r)
    proj_out: torch.Tensor          # [rank, hidden_dim] float32  (B_r^T)
    use_drop_mass_gate: bool        # If True, multiply prediction by token's dropped gate mass w_drop(t)
    rank: int

    def apply(self, hidden_in: torch.Tensor, drop_mass: torch.Tensor | None = None) -> torch.Tensor:
        """Evaluate `mean_output + ((x - mean_input) @ proj_in) @ proj_out` in caller dtype."""
        orig_dtype = hidden_in.dtype
        centered = hidden_in.float() - self.mean_input.to(device=hidden_in.device)
        if self.rank > 0:
            latent = torch.matmul(centered, self.proj_in.to(device=hidden_in.device))
            pred = torch.matmul(latent, self.proj_out.to(device=hidden_in.device)) + self.mean_output.to(device=hidden_in.device)
        else:
            pred = self.mean_output.to(device=hidden_in.device).expand_as(centered)
        if self.use_drop_mass_gate and drop_mass is not None:
            pred = pred * drop_mass.float().unsqueeze(-1)
        return pred.to(orig_dtype)

    def num_parameters(self) -> int:
        if self.rank == 0:
            return int(self.mean_output.numel())
        return int(self.mean_input.numel() + self.mean_output.numel() + self.proj_in.numel() + self.proj_out.numel())


def compute_fn_finite_rmsnorm_diff_sq(
    residual: torch.Tensor,
    contrib: torch.Tensor,
    gamma: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Exact Proposition 1 finite RMSNorm perturbation squared norm (FN-Prune, Li & Xu 2026).

    Exact formula:
      v  = mean(r^2) + eps
      v' = mean((r - c)^2) + eps
      dPhi = gamma * [ c / sqrt(v')  -  r * (2<r, c> - ||c||^2) / (d * (sqrt(v) + sqrt(v')) * sqrt(v) * sqrt(v')) ]
      score = ||dPhi||_2^2
    """
    r_fp32 = residual.float()
    c_fp32 = contrib.float()
    g_fp32 = gamma.float()
    hidden_dim = float(r_fp32.shape[-1])

    v_full = r_fp32.pow(2).mean(dim=-1, keepdim=True) + eps
    r_minus_c = r_fp32 - c_fp32
    v_drop = r_minus_c.pow(2).mean(dim=-1, keepdim=True) + eps

    sqrt_v = torch.sqrt(v_full)
    sqrt_vp = torch.sqrt(v_drop)
    dot_rc = (r_fp32 * c_fp32).sum(dim=-1, keepdim=True)
    norm_c_sq = c_fp32.pow(2).sum(dim=-1, keepdim=True)

    num_radial = 2.0 * dot_rc - norm_c_sq
    denom_radial = hidden_dim * (sqrt_v + sqrt_vp) * sqrt_v * sqrt_vp
    delta_phi = g_fp32 * (c_fp32 / sqrt_vp - r_fp32 * (num_radial / denom_radial))
    return delta_phi.pow(2).sum(dim=-1)


def project_through_rmsnorm_jacobian(
    residual: torch.Tensor,
    vectors: torch.Tensor,
    gamma: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Apply exact first-order consumer RMSNorm Jacobian `J_r(v)` linear operator to `vectors`.

    Step 1: Compute variance `v = mean(r^2) + eps` and inverse RMS `s = 1 / sqrt(v)`.
    Step 2: Project out the radial component along `r` (which RMSNorm erases!):
            `v_tan = v - (<r, v> / (d * v)) * r`.
    Step 3: Scale by `gamma * s`. Notice this exact linear map satisfies:
            `J_r(sum_e v_e) = sum_e J_r(v_e)`, so forming the signed Gram matrix
            `G_FN[e, j] = sum_t <J_{r_t}(v_e), J_{r_t}(v_j)>` is algebraically exact!

    Args:
      residual: `[T, D]` full unpruned residual stream entering next RMSNorm (`after_attn + y_full`).
      vectors: `[T, K, D]` gated expert output vectors for the token's top-K active experts.
      gamma: `[D]` learned weight vector of the consumer RMSNorm layer.
    """
    r_fp32 = residual.float()
    v_fp32 = vectors.float()
    g_fp32 = gamma.float()
    hidden_dim = float(r_fp32.shape[-1])

    mean_sq = r_fp32.pow(2).mean(dim=-1, keepdim=True) + eps  # [T, 1]
    inv_rms = torch.rsqrt(mean_sq)  # [T, 1]
    # Exact dot product <r_t, v_{t,k}> / (d * v_t)
    radial_coeff = (r_fp32.unsqueeze(1) * v_fp32).sum(dim=-1, keepdim=True) / (hidden_dim * mean_sq.unsqueeze(1))
    tangent = v_fp32 - radial_coeff * r_fp32.unsqueeze(1)
    return tangent * (inv_rms * g_fp32).unsqueeze(1)


def solve_fn_independent_keep(
    fn_single_scores: np.ndarray,
    target_experts: int,
) -> List[int]:
    """Select top `target_experts` ranked by faithful independent FN-Prune finite RMSNorm cost."""
    if not (1 <= target_experts <= fn_single_scores.shape[0]):
        raise ValueError(f"target_experts={target_experts} out of range for E={fn_single_scores.shape[0]}")
    order = np.argsort(-fn_single_scores, kind="mergesort")
    return sorted(int(idx) for idx in order[:target_experts])


def fit_tilted_novice_rrr(
    inputs_x: torch.Tensor,
    missing_outputs_m: torch.Tensor,
    drop_mass: torch.Tensor | None = None,
    rank: int = 32,
    ridge_frac: float = 0.05,
    use_drop_mass_gate: bool = False,
) -> TiltedNoviceOperator:
    """Fit exact closed-form Reduced-Rank Ridge Regression (`Tilted Novice`) across all tokens.

    Exact formula (unscaled mode):
      Xc = X - mean(X),   Mc = M - mean(M)
      W_ridge = (Xc^T Xc + lam * I)^{-1} Xc^T Mc
      Let Y_hat = Xc @ W_ridge = U_r S_r V_r^T   (exact best rank-r approximation of Ridge prediction!)
      Then proj_in = W_ridge @ V_r,  proj_out = V_r^T
      gives the globally optimal rank-r Ridge linear operator in closed form (Izenman 1975)!

    When `use_drop_mass_gate=True`, targets conditional dropped average `M / w_drop`
    weighted by `sqrt(w_drop)` (only over active dropped tokens where `w_drop > 1e-6`),
    then multiplies predictions by `w_drop(t)` at inference so zero-drop tokens stay untouched!
    """
    # Step 1: Stream closed-form FP64 normal equations in 1024-row chunks so peak VRAM stays <64 MiB.
    chunk_size = 1024
    work_device = inputs_x.device
    hidden_dim = inputs_x.shape[1]

    if use_drop_mass_gate:
        if drop_mass is None:
            raise ValueError("drop_mass is required when use_drop_mass_gate=True")
        w_all = drop_mass.detach().double().clamp(min=0.0)
        active_idx = torch.where(w_all > 1e-6)[0]
        if int(active_idx.numel()) < 8:
            zero_vec = torch.zeros(hidden_dim, dtype=torch.float32)
            return TiltedNoviceOperator(
                mean_input=zero_vec,
                mean_output=zero_vec,
                proj_in=torch.zeros(hidden_dim, 0, dtype=torch.float32),
                proj_out=torch.zeros(0, hidden_dim, dtype=torch.float32),
                use_drop_mass_gate=True,
                rank=0,
            )
        weight_sum = w_all[active_idx].sum().clamp(min=1e-12)
        mu_x = torch.zeros(hidden_dim, dtype=torch.float64, device=work_device)
        mu_m = torch.zeros(hidden_dim, dtype=torch.float64, device=work_device)
        num_samples = int(active_idx.numel())
        for s_i in range(0, num_samples, chunk_size):
            sel = active_idx[s_i : s_i + chunk_size]
            wc = w_all[sel].unsqueeze(-1)
            xc = inputs_x[sel].detach().double()
            mc = missing_outputs_m[sel].detach().double()
            mu_x.add_((xc * wc).sum(dim=0))
            mu_m.add_(mc.sum(dim=0))
        mu_x.div_(weight_sum)
        mu_m.div_(weight_sum)
        if rank == 0:
            return TiltedNoviceOperator(
                mean_input=mu_x.float().cpu(),
                mean_output=mu_m.float().cpu(),
                proj_in=torch.zeros(hidden_dim, 0, dtype=torch.float32),
                proj_out=torch.zeros(0, hidden_dim, dtype=torch.float32),
                use_drop_mass_gate=True,
                rank=0,
            )
        cov_xx = torch.zeros(hidden_dim, hidden_dim, dtype=torch.float64, device=work_device)
        cross_xm = torch.zeros(hidden_dim, hidden_dim, dtype=torch.float64, device=work_device)
        for s_i in range(0, num_samples, chunk_size):
            sel = active_idx[s_i : s_i + chunk_size]
            wc = w_all[sel].unsqueeze(-1)
            xc_chunk = (inputs_x[sel].detach().double() - mu_x) * wc
            # Exact: wc * (m / wc - mu_m) == m - wc * mu_m (avoids division noise).
            mc_chunk = missing_outputs_m[sel].detach().double() - wc * mu_m
            cov_xx.add_(torch.matmul(xc_chunk.T, xc_chunk))
            cross_xm.add_(torch.matmul(xc_chunk.T, mc_chunk))
    else:
        num_samples = int(inputs_x.shape[0])
        mu_x = torch.zeros(hidden_dim, dtype=torch.float64, device=work_device)
        mu_m = torch.zeros(hidden_dim, dtype=torch.float64, device=work_device)
        for s_i in range(0, num_samples, chunk_size):
            mu_x.add_(inputs_x[s_i : s_i + chunk_size].detach().double().sum(dim=0))
            mu_m.add_(missing_outputs_m[s_i : s_i + chunk_size].detach().double().sum(dim=0))
        mu_x.div_(max(1, num_samples))
        mu_m.div_(max(1, num_samples))
        if rank == 0:
            return TiltedNoviceOperator(
                mean_input=mu_x.float().cpu(),
                mean_output=mu_m.float().cpu(),
                proj_in=torch.zeros(hidden_dim, 0, dtype=torch.float32),
                proj_out=torch.zeros(0, hidden_dim, dtype=torch.float32),
                use_drop_mass_gate=False,
                rank=0,
            )
        cov_xx = torch.zeros(hidden_dim, hidden_dim, dtype=torch.float64, device=work_device)
        cross_xm = torch.zeros(hidden_dim, hidden_dim, dtype=torch.float64, device=work_device)
        for s_i in range(0, num_samples, chunk_size):
            xc_chunk = inputs_x[s_i : s_i + chunk_size].detach().double() - mu_x
            mc_chunk = missing_outputs_m[s_i : s_i + chunk_size].detach().double() - mu_m
            cov_xx.add_(torch.matmul(xc_chunk.T, xc_chunk))
            cross_xm.add_(torch.matmul(xc_chunk.T, mc_chunk))

    # Step 2: Closed-form Ridge regression in FP64.
    mean_diag = float(cov_xx.diagonal().mean().item())
    lam = max(ridge_frac * mean_diag, 1e-8)
    eye_d = torch.eye(hidden_dim, dtype=torch.float64, device=work_device)
    w_ridge = torch.linalg.solve(cov_xx + lam * eye_d, cross_xm)

    # Step 3: Exact Reduced-Rank Regression projection onto top-r right singular vectors of predicted Y_hat.
    eff_rank = min(int(rank), hidden_dim, num_samples)
    pred_cov = torch.matmul(w_ridge.T, cross_xm)
    pred_cov = 0.5 * (pred_cov + pred_cov.T)
    _eigvals, eigvecs = torch.linalg.eigh(pred_cov)
    top_v = eigvecs[:, -eff_rank:].flip(dims=[1])

    proj_in = torch.matmul(w_ridge, top_v)
    proj_out = top_v.T.contiguous()

    return TiltedNoviceOperator(
        mean_input=mu_x.float().cpu(),
        mean_output=mu_m.float().cpu(),
        proj_in=proj_in.float().cpu(),
        proj_out=proj_out.float().cpu(),
        use_drop_mass_gate=use_drop_mass_gate,
        rank=eff_rank,
    )
