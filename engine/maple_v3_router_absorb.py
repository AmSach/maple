"""MAPLE v3 Zero-Cost Closed-Form Expert Absorption & Router-Shift Correction.

Goes beyond pure expert deletion (REAP, LA-REAP, HOPE) without adding ANY extra
parameters or latency at inference:
  - When experts in D are excised from an MoE layer, the missing residual is:
      r_miss(x) = y_full(x) - sum_{s in S} g'_s(x) * f_s(x)
    Notice g'_s(x) uses the TRUE post-deletion renormalized top-k weights (including
    rank-(k+1)..(2k) fallback experts promoted into top-k after deleting D!).
  - Using pre-collected intermediate activations h_s(x) = SiLU(gate_s) * up_s of each
    surviving expert s, closed-form ridge absorption computes a rank-exact update:
      delta_W_down[s] = (sum_x r_assign_s(x) * h_s(x)^T) * (sum_x h_s(x) * h_s(x)^T + lambda I)^{-1}
    where r_assign_s(x) distributes the missing residual proportionally across the
    active surviving experts at token x (or solves jointly via block ridge).
  - Folding `delta_W_down[s]` directly into `W_down[s]` keeps the exact original
    model shape, kernel path, and token speed while recovering lost directions!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


@dataclass
class AbsorptionMetrics:
    """Honest before/after output reconstruction MSE diagnostics."""

    error_before_mse: float
    error_after_mse: float
    error_reduction_pct: float
    mean_delta_rel_norm: float


def compute_post_deletion_moe_output(
    router_logits: torch.Tensor,
    expert_outputs: torch.Tensor,
    keep_mask: torch.Tensor,
    top_k: int,
    norm_topk: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute TRUE post-deletion MoE output including top-k fallback substitution.

    Step 1: Mask excised experts to -inf before top-k selection so rank-(k+1)+ experts
            properly enter the active set exactly as llama.cpp / PyTorch do at runtime.
    Step 2: Apply softmax/renormalization over the surviving top-k logits.
    Returns (y_pruned [N, d], top_idx [N, k], top_weights [N, k]).
    """
    masked_logits = router_logits.float().masked_fill(~keep_mask.unsqueeze(0), float("-inf"))
    probs_full = torch.softmax(masked_logits, dim=-1)
    top_w, top_idx = torch.topk(probs_full, k=top_k, dim=-1, sorted=False)
    if norm_topk:
        top_w = top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-20)

    # Gather [N, k, d] expert outputs corresponding to the substituted active experts.
    num_tokens, _, hidden_dim = expert_outputs.shape
    gather_idx = top_idx.unsqueeze(-1).expand(num_tokens, top_k, hidden_dim)
    selected_out = torch.gather(expert_outputs.float(), dim=1, index=gather_idx)
    y_pruned = (selected_out * top_w.unsqueeze(-1)).sum(dim=1)
    return y_pruned, top_idx, top_w


@torch.no_grad()
def absorb_dropped_experts_closed_form(
    router_logits: torch.Tensor,
    expert_mid_acts: torch.Tensor,
    down_weights: torch.Tensor,
    keep_mask: torch.Tensor,
    top_k: int,
    norm_topk: bool = True,
    ridge_lambda: float = 1e-2,
    max_relative_delta: float = 0.35,
) -> Tuple[torch.Tensor, AbsorptionMetrics]:
    """Fold dropped expert residuals into surviving experts' W_down via Ridge regression.

    Shapes:
      router_logits   : [N, E]
      expert_mid_acts : [N, E, d_ff]  (post-activation SwiGLU/SiTU hidden states per token)
      down_weights    : [E, d, d_ff]  (original FP32/BF16 expert down_proj matrices)
      keep_mask       : [E] bool      (True = survive, False = excised)

    Note: The trust-region cap `max_relative_delta` prevents overfitting on small
    calibration sets and keeps absorbed matrices well-conditioned before quantization.
    """
    num_tokens, num_experts, d_ff = expert_mid_acts.shape
    hidden_dim = down_weights.shape[1]
    device = down_weights.device

    # Step 1: Compute exact unpruned teacher output y_full [N, d] matching down_weights [E, d, d_ff].
    full_outputs = torch.matmul(
        expert_mid_acts.float().permute(1, 0, 2),
        down_weights.float().transpose(1, 2),
    ).permute(1, 0, 2)

    all_true = torch.ones(num_experts, dtype=torch.bool, device=device)
    y_full, _, _ = compute_post_deletion_moe_output(router_logits, full_outputs, all_true, top_k=top_k, norm_topk=norm_topk)

    # Step 2: Compute TRUE post-deletion output y_pruned (with fallback expert promotion!).
    y_pruned, pruned_idx, pruned_w = compute_post_deletion_moe_output(
        router_logits, full_outputs, keep_mask, top_k=top_k, norm_topk=norm_topk
    )
    residual = y_full - y_pruned  # [N, d]
    err_before = float(F.mse_loss(y_pruned, y_full).item())

    # Step 3: Solve closed-form Ridge delta_W_down for each surviving expert s.
    # Exact formula: delta_W_s = (R_s^T H_s) (H_s^T H_s + lambda_eff * I)^{-1}
    # where H_s scales each token's mid activation by its post-deletion gate weight g'_s(x).
    updated_down = down_weights.float().clone()
    eye_dff = torch.eye(d_ff, dtype=torch.float64, device=device)
    rel_norms = []

    kept_ids = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1).tolist()
    # Active-token share vector assigns residual proportionally to each active expert's weight.
    w_sum = pruned_w.sum(dim=-1, keepdim=True).clamp(min=1e-20)
    share_weights = pruned_w / w_sum

    for expert_id in kept_ids:
        matches = (pruned_idx == expert_id)
        if not matches.any():
            continue
        tok_pos, slot_pos = torch.where(matches)
        gate_w = pruned_w[tok_pos, slot_pos].double().unsqueeze(-1)  # [m, 1]
        share_w = share_weights[tok_pos, slot_pos].double().unsqueeze(-1)  # [m, 1]

        # H_s[t] = g'_s(t) * mid_s(t); absorbing delta_W_s gives g'_s * (delta_W_s @ mid_s) = delta_W_s @ H_s.
        h_mat = expert_mid_acts[tok_pos, expert_id].double() * gate_w  # [m, d_ff]
        r_mat = residual[tok_pos].double() * share_w  # [m, d]

        gram_h = h_mat.T @ h_mat  # [d_ff, d_ff]
        mean_diag = float(torch.diagonal(gram_h).mean().item())
        lambda_eff = max(ridge_lambda * max(mean_diag, 1e-12), 1e-12)
        rhs = r_mat.T @ h_mat  # [d, d_ff]

        delta_w = torch.linalg.solve(gram_h + lambda_eff * eye_dff, rhs.T).T  # [d, d_ff]
        orig_norm = float(updated_down[expert_id].double().norm().item())
        delta_norm = float(delta_w.norm().item())
        if orig_norm > 1e-12 and delta_norm > max_relative_delta * orig_norm:
            scale_cap = (max_relative_delta * orig_norm) / delta_norm
            delta_w = delta_w * scale_cap
            delta_norm = max_relative_delta * orig_norm

        updated_down[expert_id] = (updated_down[expert_id].double() + delta_w).float()
        rel_norms.append(delta_norm / max(orig_norm, 1e-12))

    # Step 4: Verify true post-absorption MSE including fallback routing!
    new_outputs = torch.matmul(expert_mid_acts.float().permute(1, 0, 2), updated_down.transpose(1, 2)).permute(1, 0, 2)
    y_after, _, _ = compute_post_deletion_moe_output(
        router_logits, new_outputs, keep_mask, top_k=top_k, norm_topk=norm_topk
    )
    err_after = float(F.mse_loss(y_after, y_full).item())
    reduction_pct = (1.0 - (err_after / max(err_before, 1e-18))) * 100.0
    mean_rel = sum(rel_norms) / max(1, len(rel_norms))

    metrics = AbsorptionMetrics(
        error_before_mse=err_before,
        error_after_mse=err_after,
        error_reduction_pct=reduction_pct,
        mean_delta_rel_norm=mean_rel,
    )
    return updated_down.to(down_weights.dtype), metrics
