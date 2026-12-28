"""MAPLE-GateLS: Closed-Form Oracle Gate Reconstruction & Zero-Extra-Byte Router Refit.

Hypothesis:
  In `OLMoE-1B-7B` (`64 -> 32` experts), `MAPLE-Seq` already slashed `WT2_1024` from
  `41.65` (`FN-Prune`) to `24.23` using just ONE static scalar `alpha_e` per kept expert
  (`32` numbers per layer!). Yet the surviving router matrix `gate.weight` (`[32, 2048]`)
  stays completely frozen at its 64-expert weights!

  `MAPLE-GateLS` upgrades routing strictly in closed form (`0.000%` extra bytes, ZERO backprop):
    1. Exact Per-Token Optimal Weights (`solve_token_optimal_gate_weights`):
       For every token `t` with active surviving top-k expert outputs `V_t = [f_{e_1}(x_t), ..., f_{e_k}(x_t)]`
       (`d x k`) and exact unpruned teacher MoE output `y_t` (`d`), solves the tiny `[k, k]` Ridge system:
         w*_t = (V_t^T V_t + lam * I)^{-1} (V_t^T y_t + lam * w_init_t)
       (Shrinking cleanly toward the frozen baseline weights `w_init_t` prevents sign flips
       and blowups on rare tokens!).
    2. Exact Closed-Form Router Refit (`refit_router_logits_ridge`):
       Converts positive target weights `w*_{t,e}` (including ALL kept experts whose `V_{t,e}`
       strongly correlates with the missing residual `y_t`!) into target router logits:
         z*_t = log(softmax_probs*_t) - mean_e(log(softmax_probs*_t))
       and solves the well-conditioned global Ridge problem (`N=65k tok` vs `p=2048`, `N/p=32x`!):
         W_gate_new^T = (X^T X + lam_g * I)^{-1} X^T Z*
       Or **direct residual logit delta** `dW_gate` shrunk safely toward `W_gate_orig`!
    3. Exact Linear `RMSNorm` / Next-Layer `QKV` Input Drift Healing (`fit_residual_drift_absorber`):
       Fits closed-form `W_fix = (H_s^T H_s + lam * I)^{-1} H_s^T H_t` across all tokens to
       diagnose cross-layer compounding error with zero extra weights.
"""

from __future__ import annotations

from typing import Tuple

import torch


def solve_token_optimal_gate_weights(
    expert_outputs_tkd: torch.Tensor,
    target_td: torch.Tensor,
    init_weights_tk: torch.Tensor,
    ridge_frac: float = 0.05,
    min_w: float = 0.0,
    max_w: float = 1.5,
) -> torch.Tensor:
    """Solve batched `[T, K, K]` exact closed-form Ridge for optimal surviving gate weights `w*_t`.

    Objective per token `t`:
      min_{w_t} || sum_k w_{t,k} v_{t,k} - y_t ||_2^2 + lam_t * || w_t - w_init_t ||_2^2

    Exact closed-form solution:
      w*_t = (G_t + lam_t * I)^{-1} (b_t + lam_t * w_init_t)
      where G_t = V_t V_t^T (`[K, K]`), b_t = V_t y_t (`[K]`).
    """
    v_fp32 = expert_outputs_tkd.detach().float()   # [T, K, D]
    y_fp32 = target_td.detach().float()            # [T, D]
    w0 = init_weights_tk.detach().float()          # [T, K]
    num_t, top_k, _dim = v_fp32.shape

    gram_tkk = torch.bmm(v_fp32, v_fp32.transpose(1, 2))               # [T, K, K]
    rhs_tk = torch.bmm(v_fp32, y_fp32.unsqueeze(-1)).squeeze(-1)       # [T, K]
    mean_diag = gram_tkk.diagonal(dim1=1, dim2=2).mean(dim=-1).clamp(min=1e-8)  # [T]
    lam = (ridge_frac * mean_diag).view(num_t, 1, 1)

    eye_k = torch.eye(top_k, dtype=torch.float32, device=v_fp32.device).unsqueeze(0)
    lhs = gram_tkk + lam * eye_k
    rhs = rhs_tk + lam.squeeze(-1) * w0
    w_opt = torch.linalg.solve(lhs, rhs.unsqueeze(-1)).squeeze(-1)
    return torch.clamp(w_opt, min=min_w, max=max_w)


def compute_router_delta_ridge(
    cov_xx: torch.Tensor,
    cross_x_delta_z: torch.Tensor,
    ridge_frac: float = 0.25,
) -> torch.Tensor:
    """Solve exact FP64 closed-form router weight update `delta_W^T = (X^T X + lam I)^{-1} X^T dZ`.

    Returns `delta_W` shaped `[num_experts_kept, hidden_dim]` ready to add to `gate.weight`.
    """
    c_xx = 0.5 * (cov_xx.detach().double() + cov_xx.detach().double().T)
    hidden_dim = int(c_xx.shape[0])
    mean_diag = max(float(c_xx.diagonal().mean().item()), 1e-12)
    lam = max(float(ridge_frac) * mean_diag, 1e-10)
    eye_d = torch.eye(hidden_dim, dtype=torch.float64, device=c_xx.device)
    delta_t = torch.linalg.solve(c_xx + lam * eye_d, cross_x_delta_z.detach().double())
    return delta_t.T.contiguous().float()


def solve_oracle_all_kept_weights(
    kept_outputs_ted: torch.Tensor,
    target_td: torch.Tensor,
    init_probs_te: torch.Tensor,
    ridge_frac: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute optimal dense weights across ALL kept experts `E_k` + best positive top-k subset.

    Returns `(w_opt_dense [T, E_k], best_topk_residual_mse)`.
    """
    v_fp32 = kept_outputs_ted.detach().float()   # [T, E_k, D]
    y_fp32 = target_td.detach().float()          # [T, D]
    p0 = init_probs_te.detach().float()          # [T, E_k]
    num_t, num_ek, _dim = v_fp32.shape

    gram = torch.bmm(v_fp32, v_fp32.transpose(1, 2))
    rhs = torch.bmm(v_fp32, y_fp32.unsqueeze(-1)).squeeze(-1)
    mean_diag = gram.diagonal(dim1=1, dim2=2).mean(dim=-1).clamp(min=1e-8)
    lam = (ridge_frac * mean_diag).view(num_t, 1, 1)
    eye_e = torch.eye(num_ek, dtype=torch.float32, device=v_fp32.device).unsqueeze(0)
    w_opt = torch.linalg.solve(gram + lam * eye_e, (rhs + lam.squeeze(-1) * p0).unsqueeze(-1)).squeeze(-1)
    y_hat = torch.bmm(w_opt.unsqueeze(1), v_fp32).squeeze(1)
    mse = (y_fp32 - y_hat).pow(2).sum(dim=-1).mean()
    return w_opt, mse
