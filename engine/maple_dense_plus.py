"""MAPLE-Dense++: Zero-Extra-Byte Stock-Engine MoE Compression (`48E / 32E / 24E / 16E`).

Designed for unmodified `llama.cpp` / `vLLM` / `MLX` (no custom wrapper, zero extra bytes):
  1. `score_experts_dkld`: router-probability-squared * output-energy importance score.
  2. `solve_nonuniform_flexe_budget`: non-uniform per-layer expert allocation (`FlexE`)
     that shifts experts from redundant layers to sensitive layers at fixed total count.
  3. `fit_gatels_router_refit`: closed-form Ridge refit of per-expert output scales
     folded into `down_proj.weight` (`alpha_e`) so surviving experts reconstruct the
     unpruned MoE output without changing the model architecture.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def score_experts_dkld(
    router_probs: torch.Tensor,
    expert_output_sq_norms: torch.Tensor,
) -> torch.Tensor:
    """Compute per-expert `dKLD`-proxy importance: `sum_t p_{t,e}^2 * ||y_{t,e}||_2^2`."""
    return (router_probs.float().pow(2) * expert_output_sq_norms.float()).sum(dim=0)


def solve_nonuniform_flexe_budget(
    layer_scores: Sequence[Sequence[float]],
    target_total_kept: int,
    min_keep_per_layer: int = 8,
    max_keep_per_layer: Optional[int] = None,
) -> List[int]:
    """Allocate `target_total_kept` experts across layers by marginal importance gain."""
    num_layers = len(layer_scores)
    if num_layers == 0:
        return []
    sorted_layers = [sorted((float(s) for s in sc), reverse=True) for sc in layer_scores]
    caps = [
        min(len(sc), max_keep_per_layer) if max_keep_per_layer is not None else len(sc)
        for sc in sorted_layers
    ]
    kept = [min(min_keep_per_layer, caps[li]) for li in range(num_layers)]
    remaining = int(target_total_kept) - sum(kept)

    while remaining > 0:
        best_li = -1
        best_gain = -1.0
        for li in range(num_layers):
            if kept[li] >= caps[li]:
                continue
            gain = sorted_layers[li][kept[li]]
            if gain > best_gain:
                best_gain = gain
                best_li = li
        if best_li < 0:
            break
        kept[best_li] += 1
        remaining -= 1

    return kept


@torch.no_grad()
def fit_alpha_closed_form(
    weighted_expert_outputs: torch.Tensor,
    teacher_out: torch.Tensor,
    ridge: float = 1e-2,
    alpha_min: float = 0.50,
    alpha_max: float = 2.00,
) -> torch.Tensor:
    """Solve `(G + ridge * I) alpha = G_target` for per-expert `alpha_e` in `[alpha_min, alpha_max]`.

    `weighted_expert_outputs`: `[N_tokens, K_kept, hidden_dim]`
    `teacher_out`: `[N_tokens, hidden_dim]`
    """
    n_tok, k_kept, h_dim = weighted_expert_outputs.shape
    if k_kept == 0:
        return torch.empty((0,), device=weighted_expert_outputs.device, dtype=torch.float32)

    # Flatten [N_tokens * hidden_dim, K_kept]
    a_mat = weighted_expert_outputs.permute(0, 2, 1).reshape(n_tok * h_dim, k_kept).float()
    b_vec = teacher_out.reshape(n_tok * h_dim).float()
    gram = a_mat.T @ a_mat
    rhs = a_mat.T @ b_vec
    diag_mean = gram.diagonal().mean().clamp(min=1e-6)
    eye = torch.eye(k_kept, device=gram.device, dtype=torch.float32)
    alpha = torch.linalg.solve(gram + (ridge * diag_mean) * eye, rhs + (ridge * diag_mean))
    return torch.clamp(alpha, min=alpha_min, max=alpha_max)


@torch.no_grad()
def apply_maple_dense_plus_layer(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    keep_indices: Sequence[int],
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
    ridge: float = 1e-2,
) -> Tuple[float, float]:
    """Slice `layer.mlp` to `keep_indices` and fold closed-form `alpha_e` into `down_proj.weight`."""
    mlp = layer.mlp
    num_experts = len(mlp.experts)
    gate_w_full = mlp.gate.weight.detach().to(device=device, dtype=torch.float32)

    x_list: List[torch.Tensor] = []
    for t in moe_inputs_cpu:
        x_t = t.to(device=device, dtype=torch.float32)
        if x_t.dim() == 3:
            x_t = x_t.reshape(-1, x_t.shape[-1])
        x_list.append(x_t)
    x_all = torch.cat(x_list, dim=0)

    # Step 1: Teacher MoE output on full unpruned layer.
    logits_full = F.linear(x_all, gate_w_full)
    probs_full = F.softmax(logits_full, dim=-1)
    top_val_f, top_idx_f = torch.topk(probs_full, k=top_k, dim=-1)
    top_val_f = top_val_f / top_val_f.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    teacher_out = torch.zeros_like(x_all)
    for eid in range(num_experts):
        mask = top_idx_f == eid
        if not mask.any():
            continue
        tok_idx, k_pos = torch.where(mask)
        w_tok = top_val_f[tok_idx, k_pos].unsqueeze(-1)
        exp = mlp.experts[eid]
        x_e = x_all[tok_idx].to(dtype)
        act_e = F.silu(exp.gate_proj(x_e)) * exp.up_proj(x_e)
        teacher_out.index_add_(0, tok_idx, w_tok * exp.down_proj(act_e).float())

    # Step 2: Slice experts and gate in-place (stock-engine compatible).
    keep_list = [int(i) for i in keep_indices]
    mlp.experts = nn.ModuleList([mlp.experts[i] for i in keep_list])
    idx_t = torch.tensor(keep_list, dtype=torch.long, device=device)
    mlp.gate.weight = nn.Parameter(gate_w_full[idx_t].to(dtype).contiguous())
    mlp.gate.num_experts = len(keep_list)
    if hasattr(mlp, "num_experts"):
        mlp.num_experts = len(keep_list)

    # Step 3: Collect per-kept-expert weighted outputs and fit closed-form alpha_e.
    k_kept = len(keep_list)
    logits_k = F.linear(x_all, mlp.gate.weight.detach().float())
    probs_k = F.softmax(logits_k, dim=-1)
    top_val_k, top_idx_k = torch.topk(probs_k, k=min(top_k, k_kept), dim=-1)
    top_val_k = top_val_k / top_val_k.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    weighted_out = torch.zeros((x_all.shape[0], k_kept, x_all.shape[1]), device=device, dtype=torch.float32)
    for new_eid in range(k_kept):
        mask = top_idx_k == new_eid
        if not mask.any():
            continue
        tok_idx, k_pos = torch.where(mask)
        w_tok = top_val_k[tok_idx, k_pos].unsqueeze(-1)
        exp = mlp.experts[new_eid]
        x_e = x_all[tok_idx].to(dtype)
        act_e = F.silu(exp.gate_proj(x_e)) * exp.up_proj(x_e)
        weighted_out[tok_idx, new_eid, :] = w_tok * exp.down_proj(act_e).float()

    pre_mse = float(F.mse_loss(weighted_out.sum(dim=1), teacher_out).item())
    alpha = fit_alpha_closed_form(weighted_out, teacher_out, ridge=ridge)
    for new_eid in range(k_kept):
        mlp.experts[new_eid].down_proj.weight.data.mul_(alpha[new_eid].to(dtype))

    post_out = (weighted_out * alpha.view(1, k_kept, 1)).sum(dim=1)
    post_mse = float(F.mse_loss(post_out, teacher_out).item())
    return pre_mse, post_mse
