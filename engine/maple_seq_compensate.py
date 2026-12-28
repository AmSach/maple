"""Zero-Training Closed-Form Compensation for Sequential MoE Pruning (`MAPLE-Seq`).

Replaces naive delete-and-pray pruning with exact closed-form linear algebra folded
directly into surviving experts' `down_proj` matrices:
  - Zero extra parameters
  - Zero runtime latency overhead
  - Zero gradient steps, zero AdamW states, zero training epochs

Three clean building blocks (all testable independently on CPU/GPU):
  1. `solve_post_deletion_alpha_scales`:
     Closed-form Ridge solve for scalar multipliers `alpha_e` per kept expert under
     TRUE post-deletion top-k routing (folded into `down_proj[e] *= alpha_e`).
  2. `solve_down_proj_gauss_seidel_updates`:
     GPTQ-style closed-form damped Gauss-Seidel Ridge compensation solving
     `min_{dW_e} sum_{t routed to e} || dW_e @ z_{t,e} - residual_t ||_2^2 + lam ||dW_e||_F^2`
     across surviving experts sequentially so co-activated experts share the residual
     without overshooting (`top_k = 8` coupling).
  3. `find_dropped_expert_twins`:
     Activation-weighted Gram cosine matching mapping each dropped expert `d` to its
     closest surviving twin `k*` for direct residual-merge initialization ablations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class SequentialCompConfig:
    """Hyperparameters controlling damping and regularization of closed-form updates."""

    alpha_ridge_frac: float = 0.02
    alpha_min: float = 0.65
    alpha_max: float = 1.45
    matrix_ridge_frac: float = 0.10
    damping: float = 0.70
    num_sweeps: int = 2
    min_tokens_per_expert: int = 16
    max_relative_delta_norm: float = 0.50

    def validate(self) -> None:
        if self.alpha_ridge_frac < 0.0 or self.matrix_ridge_frac <= 0.0:
            raise ValueError("Ridge fractions must be non-negative (and matrix_ridge_frac > 0)")
        if not (0.0 < self.damping <= 1.0):
            raise ValueError(f"damping must lie in (0, 1], got {self.damping}")
        if self.num_sweeps < 1:
            raise ValueError(f"num_sweeps must be >= 1, got {self.num_sweeps}")
        if self.alpha_min > self.alpha_max:
            raise ValueError("alpha_min cannot exceed alpha_max")


def solve_post_deletion_alpha_scales(
    post_gram: torch.Tensor,
    cross_target: torch.Tensor,
    config: SequentialCompConfig,
) -> torch.Tensor:
    """Solve Ridge-anchored scalar compensation `alpha` folded directly into `down_proj`.

    Exact formula:
      min_alpha sum_t || sum_e alpha_e v'_e(t) - y*_t ||_2^2
                + lam * sum_e G_ee * (alpha_e - 1)^2
      => (G_post + lam * diag(G_post)) alpha = b_post + lam * diag(G_post) * 1
    """
    config.validate()
    gram_fp64 = 0.5 * (post_gram.double() + post_gram.double().T)
    rhs_fp64 = cross_target.double()
    num_kept = gram_fp64.shape[0]
    diag_vals = gram_fp64.diagonal().clamp(min=1e-12)

    # Step 1: Anchor rare experts smoothly toward 1.0 via diagonal-proportional Ridge.
    ridge_diag = config.alpha_ridge_frac * diag_vals
    system_matrix = gram_fp64 + torch.diag(ridge_diag) + 1e-12 * torch.eye(
        num_kept, dtype=torch.float64, device=gram_fp64.device
    )
    rhs_anchored = rhs_fp64 + ridge_diag
    alpha = torch.linalg.solve(system_matrix, rhs_anchored)

    # Step 2: Clamp outliers so rare routing spikes never destabilize residual variance.
    return alpha.clamp(min=config.alpha_min, max=config.alpha_max).float()


def find_dropped_expert_twins(
    full_gram: np.ndarray,
    keep_indices: Sequence[int],
) -> Dict[int, int]:
    """Map every dropped expert to its highest positive cosine-similarity kept twin."""
    num_experts = full_gram.shape[0]
    keep_set = set(int(idx) for idx in keep_indices)
    keep_arr = np.asarray(sorted(keep_set), dtype=np.int64)
    diag_norms = np.sqrt(np.maximum(np.diag(full_gram), 1e-18))

    twin_map: Dict[int, int] = {}
    for dropped_idx in range(num_experts):
        if dropped_idx in keep_set:
            continue
        sims = full_gram[dropped_idx, keep_arr] / (diag_norms[dropped_idx] * diag_norms[keep_arr])
        best_pos = int(np.argmax(sims))
        twin_map[dropped_idx] = int(keep_arr[best_pos])
    return twin_map


def solve_down_proj_gauss_seidel_updates(
    down_proj_weights: torch.Tensor,
    gated_mid_activations: Sequence[torch.Tensor],
    token_indices_per_expert: Sequence[torch.Tensor],
    initial_residuals: torch.Tensor,
    config: SequentialCompConfig,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute exact closed-form damped Gauss-Seidel Ridge updates for surviving `down_proj`.

    Step 1: Measure baseline layer residual energy ||R_0||_F^2.
    Step 2: Sweep over surviving experts `e = 0..k-1`; solve the exact Ridge normal
            equations `(Z_e^T Z_e + lam_e I) dW_e^T = Z_e^T R[tok_e]` in FP32/FP64.
    Step 3: Apply a safety norm cap (`max_relative_delta_norm * ||W_e||_F`) and damping
            factor so co-activated experts never overshoot or overfit calibration tokens.
    Step 4: Subtract `damping * Z_e @ dW_e^T` directly from the shared residual buffer so
            later experts only absorb the remaining unexplained error!

    Args:
      down_proj_weights: Tensor `[K, hidden_dim, inter_dim]` (surviving experts only).
      gated_mid_activations: List of length `K`; entry `e` has `[N_e, inter_dim]` equal
        to `g'_{t,e} * act(gate_e(x_t)) * up_e(x_t)` (post-deletion gate weight included).
      token_indices_per_expert: List of length `K`; entry `e` has `int64 [N_e]` mapping
        each row back into `initial_residuals`.
      initial_residuals: Tensor `[N_tokens, hidden_dim]` equal to `y*_target - y_pruned`.
      config: Regularization, damping, and safety-cap configuration.

    Returns:
      Tuple `(updated_down_proj_weights, diagnostics_dict)`.
    """
    config.validate()
    num_kept, hidden_dim, inter_dim = down_proj_weights.shape
    if len(gated_mid_activations) != num_kept or len(token_indices_per_expert) != num_kept:
        raise ValueError("Activation and token-index lists must match down_proj_weights.shape[0]")

    work_device = down_proj_weights.device
    updated_weights = down_proj_weights.detach().float().clone()
    residual_buffer = initial_residuals.detach().float().clone()
    init_energy = float(residual_buffer.pow(2).sum().item())

    # Step 1: Precompute each active expert's damped inverse Hessian factor `(Z^T Z + lam I)`
    # once outside the sweep loop (saves compute when `num_sweeps >= 2`).
    eye_inter = torch.eye(inter_dim, dtype=torch.float32, device=work_device)
    active_experts: List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    skipped_low_tokens = 0
    for expert_local in range(num_kept):
        z_mat = gated_mid_activations[expert_local].detach().to(device=work_device, dtype=torch.float32)
        tok_idx = token_indices_per_expert[expert_local].detach().to(device=work_device, dtype=torch.long)
        if z_mat.shape[0] < config.min_tokens_per_expert:
            skipped_low_tokens += 1
            continue
        gram_z = torch.matmul(z_mat.T, z_mat)
        # Exact formula: lam_e = matrix_ridge_frac * mean_diag(Z_e^T Z_e)
        mean_diag = float(gram_z.diagonal().mean().item())
        if mean_diag <= 1e-12:
            skipped_low_tokens += 1
            continue
        ridge_lambda = max(config.matrix_ridge_frac * mean_diag, 1e-8)
        hessian_reg = gram_z + ridge_lambda * eye_inter
        active_experts.append((expert_local, z_mat, tok_idx, hessian_reg))

    # Step 2: Sort descending by token count so high-traffic backbone experts absorb first.
    active_experts.sort(key=lambda item: int(item[1].shape[0]), reverse=True)
    capped_updates = 0
    max_observed_rel_delta = 0.0

    for _sweep_idx in range(config.num_sweeps):
        for expert_local, z_mat, tok_idx, hessian_reg in active_experts:
            current_res = residual_buffer[tok_idx]  # [N_e, hidden_dim]
            rhs = torch.matmul(z_mat.T, current_res)  # [inter_dim, hidden_dim]
            delta_t = torch.linalg.solve(hessian_reg, rhs)  # [inter_dim, hidden_dim]
            delta_w = config.damping * delta_t.T  # [hidden_dim, inter_dim]

            if not torch.isfinite(delta_w).all():
                continue

            # Step 3: Guard relative Frobenius norm so rare outliers cannot wreck an expert.
            base_norm = float(updated_weights[expert_local].norm().item())
            delta_norm = float(delta_w.norm().item())
            rel_norm = delta_norm / max(base_norm, 1e-12)
            if rel_norm > config.max_relative_delta_norm:
                scale = (config.max_relative_delta_norm * max(base_norm, 1e-12)) / max(delta_norm, 1e-12)
                delta_w = delta_w * scale
                rel_norm = config.max_relative_delta_norm
                capped_updates += 1
            if rel_norm > max_observed_rel_delta:
                max_observed_rel_delta = rel_norm

            # Step 4: Fold update into `W_down[e]` and subtract exact explained residual.
            updated_weights[expert_local].add_(delta_w)
            explained = torch.matmul(z_mat, delta_w.T)  # [N_e, hidden_dim]
            residual_buffer.index_add_(0, tok_idx, -explained)

    final_energy = float(residual_buffer.pow(2).sum().item())
    reduction_pct = (1.0 - final_energy / max(init_energy, 1e-18)) * 100.0
    diagnostics = {
        "init_residual_energy": init_energy,
        "final_residual_energy": final_energy,
        "residual_reduction_pct": reduction_pct,
        "active_experts": float(len(active_experts)),
        "skipped_low_token_experts": float(skipped_low_tokens),
        "capped_updates": float(capped_updates),
        "max_relative_delta_norm": max_observed_rel_delta,
    }
    return updated_weights.to(dtype=down_proj_weights.dtype), diagnostics
