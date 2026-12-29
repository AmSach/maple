"""MAPLE-Elastic-BlockOBS: Variable `n_e:16` Knapsack + Intra-Block OBS + INT4/INT3 Co-Design.

Combines:
  1. Exact per-expert `n_e:16` bit-budget knapsack (`0 | 3..12 | 16`) accounting for
     weights, 1-bit sparsity bitmap (when `0 < n_e < 16`), and group-64 FP16 scales
     (when `weight_bits < 16`).
  2. `apply_block16_obs_refit` (`MAPLE-BlockOBS-7x7` + `RowRescale`) per kept expert.
  3. Optional symmetric group-wise `INT4` / `INT3` quantization on surviving weights.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from maple_flexnm_plus import apply_block16_obs_refit


def compute_expert_elastic_bpw(
    keep_n: int,
    group_m: int = 16,
    weight_bits: int = 4,
    quant_group_size: int = 64,
) -> float:
    """Return exact bits per original weight for an expert at `keep_n:group_m` and `weight_bits`."""
    if keep_n <= 0:
        return 0.0
    density = float(keep_n) / float(group_m)
    bitmap_bits = 1.0 if keep_n < group_m else 0.0
    scale_bits = (16.0 / float(quant_group_size)) if weight_bits < 16 else 0.0
    return density * float(weight_bits) + bitmap_bits + scale_bits


def quantize_symmetric_groupwise(
    weight: torch.Tensor,
    bits: int = 4,
    group_size: int = 64,
) -> torch.Tensor:
    """Fake-quantize `weight` symmetrically per `group_size` input columns, preserving exact zeros."""
    if bits >= 16:
        return weight
    orig_dtype = weight.dtype
    w = weight.detach().float()
    out_dim, in_dim = w.shape
    if in_dim % group_size != 0:
        raise ValueError(f"in_dim={in_dim} must be divisible by group_size={group_size}")
    qmax = float((1 << (bits - 1)) - 1)
    w_grp = w.view(out_dim, in_dim // group_size, group_size)
    max_abs = w_grp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / qmax
    q = torch.clamp(torch.round(w_grp / scale), -qmax, qmax)
    w_q = (q * scale).view(out_dim, in_dim)
    # Preserve exact structural zeros from n:16 sparsity
    w_q = torch.where(w == 0.0, torch.zeros_like(w_q), w_q)
    return w_q.to(orig_dtype)


def solve_elastic_blockobs_allocation(
    expert_scores: Sequence[float],
    budget_bpw_total: float,
    candidate_levels: Sequence[int] = (0, 3, 5, 7, 9, 11, 16),
    group_m: int = 16,
    weight_bits: int = 4,
    quant_group_size: int = 64,
) -> Tuple[List[int], float]:
    """Greedy marginal-utility-per-bpw knapsack over `candidate_levels` under `budget_bpw_total`."""
    levels = sorted(set(int(lv) for lv in candidate_levels))
    num_experts = len(expert_scores)
    if num_experts == 0:
        return [], 0.0

    bpw_table = {
        lv: compute_expert_elastic_bpw(lv, group_m=group_m, weight_bits=weight_bits, quant_group_size=quant_group_size)
        for lv in levels
    }
    min_lv = levels[0]
    chosen = [min_lv] * num_experts
    total_bpw_budget = float(budget_bpw_total) * float(num_experts)
    used_bpw = sum(bpw_table[min_lv] for _ in range(num_experts))

    # Concave utility curve: sqrt(keep_n / group_m) * expert_score
    def _util(score: float, lv: int) -> float:
        return float(score) * ((float(lv) / float(group_m)) ** 0.5)

    # Greedy marginal gain per extra bpw
    while True:
        best_gain_per_bpw = -1.0
        best_eid = -1
        best_next_lv = -1
        for eid, sc in enumerate(expert_scores):
            cur_lv = chosen[eid]
            cur_idx = levels.index(cur_lv)
            if cur_idx + 1 >= len(levels):
                continue
            nxt_lv = levels[cur_idx + 1]
            delta_bpw = bpw_table[nxt_lv] - bpw_table[cur_lv]
            if delta_bpw <= 1e-9 or used_bpw + delta_bpw > total_bpw_budget + 1e-9:
                continue
            delta_u = _util(sc, nxt_lv) - _util(sc, cur_lv)
            ratio = delta_u / delta_bpw
            if ratio > best_gain_per_bpw:
                best_gain_per_bpw = ratio
                best_eid = eid
                best_next_lv = nxt_lv
        if best_eid < 0:
            break
        used_bpw += bpw_table[best_next_lv] - bpw_table[chosen[best_eid]]
        chosen[best_eid] = best_next_lv

    return chosen, used_bpw / float(num_experts)


@torch.no_grad()
def apply_elastic_blockobs_layer(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    num_experts: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
    keep_n_per_expert: Sequence[int],
    weight_bits: int = 16,
    quant_group_size: int = 64,
    router_weight_power: float = 2.0,
    ridge_frac: float = 0.02,
    apply_row_rescale: bool = True,
) -> Tuple[float, float]:
    """Apply per-expert `keep_n_per_expert[e]:16` BlockOBS + optional INT4/INT3 quant to `layer.mlp`."""
    mlp = layer.mlp
    gate_w = mlp.gate.weight.detach().to(device=device, dtype=torch.float32)

    x_list: List[torch.Tensor] = []
    for t in moe_inputs_cpu:
        x_t = t.to(device=device, dtype=torch.float32)
        if x_t.dim() == 3:
            x_t = x_t.reshape(-1, x_t.shape[-1])
        x_list.append(x_t)
    x_all = torch.cat(x_list, dim=0)
    hidden_dim = x_all.shape[-1]

    # Step 1: Compute router weights and teacher MoE output on calibration tokens.
    logits = F.linear(x_all, gate_w)
    probs = F.softmax(logits, dim=-1)
    top_val, top_idx = torch.topk(probs, k=top_k, dim=-1)
    top_val = top_val / top_val.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    teacher_out = torch.zeros_like(x_all)
    for eid in range(num_experts):
        mask = top_idx == eid
        if not mask.any():
            continue
        tok_idx, k_pos = torch.where(mask)
        w_tok = top_val[tok_idx, k_pos].unsqueeze(-1)
        exp = mlp.experts[eid]
        x_e = x_all[tok_idx].to(dtype)
        act_e = F.silu(exp.gate_proj(x_e)) * exp.up_proj(x_e)
        y_e = exp.down_proj(act_e).float()
        teacher_out.index_add_(0, tok_idx, w_tok * y_e)

    # Step 2: Apply per-expert BlockOBS + optional group-wise quantization.
    for eid in range(num_experts):
        keep_n = int(keep_n_per_expert[eid])
        exp = mlp.experts[eid]
        if keep_n <= 0:
            for proj in (exp.gate_proj, exp.up_proj, exp.down_proj):
                proj.weight.data.zero_()
            continue

        mask = top_idx == eid
        if not mask.any():
            if weight_bits < 16:
                for proj in (exp.gate_proj, exp.up_proj, exp.down_proj):
                    proj.weight.data.copy_(
                        quantize_symmetric_groupwise(proj.weight.data, bits=weight_bits, group_size=quant_group_size)
                    )
            continue

        tok_idx, k_pos = torch.where(mask)
        rw = (top_val[tok_idx, k_pos] ** router_weight_power).unsqueeze(-1)
        x_e = x_all[tok_idx]
        x_w = x_e * rw.sqrt()
        h_in = (x_w.T @ x_w) / float(max(1, x_e.shape[0]))

        if keep_n < 16:
            exp.gate_proj.weight.data.copy_(
                apply_block16_obs_refit(
                    exp.gate_proj.weight.data, h_in, keep_n=keep_n,
                    ridge_frac=ridge_frac, apply_row_rescale=apply_row_rescale,
                )
            )
            exp.up_proj.weight.data.copy_(
                apply_block16_obs_refit(
                    exp.up_proj.weight.data, h_in, keep_n=keep_n,
                    ridge_frac=ridge_frac, apply_row_rescale=apply_row_rescale,
                )
            )

        act_e = F.silu(exp.gate_proj(x_e.to(dtype))) * exp.up_proj(x_e.to(dtype))
        act_w = act_e.float() * rw.sqrt()
        h_down = (act_w.T @ act_w) / float(max(1, x_e.shape[0]))
        if keep_n < 16:
            exp.down_proj.weight.data.copy_(
                apply_block16_obs_refit(
                    exp.down_proj.weight.data, h_down, keep_n=keep_n,
                    ridge_frac=ridge_frac, apply_row_rescale=apply_row_rescale,
                )
            )

        if weight_bits < 16:
            for proj in (exp.gate_proj, exp.up_proj, exp.down_proj):
                proj.weight.data.copy_(
                    quantize_symmetric_groupwise(proj.weight.data, bits=weight_bits, group_size=quant_group_size)
                )

    # Step 3: Measure post-compression MoE output MSE.
    student_out = torch.zeros_like(x_all)
    for eid in range(num_experts):
        if int(keep_n_per_expert[eid]) <= 0:
            continue
        mask = top_idx == eid
        if not mask.any():
            continue
        tok_idx, k_pos = torch.where(mask)
        w_tok = top_val[tok_idx, k_pos].unsqueeze(-1)
        exp = mlp.experts[eid]
        x_e = x_all[tok_idx].to(dtype)
        act_e = F.silu(exp.gate_proj(x_e)) * exp.up_proj(x_e)
        y_e = exp.down_proj(act_e).float()
        student_out.index_add_(0, tok_idx, w_tok * y_e)

    mse_post = float(F.mse_loss(student_out, teacher_out).item())
    mse_zero = float(F.mse_loss(torch.zeros_like(teacher_out), teacher_out).item())
    return mse_zero, mse_post
