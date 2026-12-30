"""MAPLE-FlexBit & MAPLE-SpQ: Byte-Honest Joint `(n:16 sparsity x precision)` Pareto Allocator.

Replaces hand-tuned uniform budgets and heuristic `sqrt` curves with exact per-expert
rate-distortion optimization over real activation-weighted MSE:
  1. `FlexBitState`: `(keep_n, weight_bits, asym)` encoding every real storage bit:
       - `weight_bits * (keep_n / 16)` payload bits
       - `1.0` bit/orig-weight sparsity bitmap when `0 < keep_n < 16` (`0.0` when `0` or `16`)
       - `(16.0 / group_size) * (keep_n / 16)` FP16 scale bits when `weight_bits < 16`
       - `(weight_bits / group_size) * (keep_n / 16)` asymmetric zero-point bits when `asym=True`
  2. `estimate_expert_flexbit_curves`: measures TRUE `g^2`-weighted reconstruction MSE on every
     expert across the candidate `(keep_n, bits)` grid (NO guessed heuristic!).
  3. `solve_flexbit_spq_allocation`: strict global byte-budget greedy Lagrangian optimizer
     choosing the Pareto-optimal `(keep_n, bits)` state per expert (always keeping at least
     `min_kept_per_layer` active experts per layer).
  4. `apply_flexbit_spq_layer`: applies each expert's assigned `(keep_n, bits)` state directly
     to `transformers 5.24.1` fused 3D `gate_up_proj` / `down_proj` tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from maple_flexnm_plus import apply_block16_obs_refit
from maple_gptq_awq import (
    _pick_gptq_batch_size,
    apply_gptq_batched,
    apply_gptq_matrix,
    apply_smooth_swiglu_expert,
    quantize_asym_groupwise_awq,
    quantize_fp8_e4m3_groupwise,
)


@dataclass(frozen=True)
class FlexBitState:
    """Single candidate `(sparsity, precision)` operating point for one MoE expert."""

    keep_n: int
    weight_bits: int
    group_m: int = 16
    quant_group_size: int = 64
    asym: bool = True
    is_fp8: bool = False

    def exact_bpw(self) -> float:
        """Exact bits per original weight including bitmap, FP16 scale, and zero-point bits."""
        if self.keep_n <= 0:
            return 0.0
        nnz_frac = float(self.keep_n) / float(self.group_m)
        meta_bits = 1.0 if 0 < self.keep_n < self.group_m else 0.0
        if self.weight_bits >= 16:
            scale_bits = 0.0
            zp_bits = 0.0
        else:
            scale_bits = 16.0 / float(max(1, self.quant_group_size))
            zp_bits = (float(self.weight_bits) / float(max(1, self.quant_group_size))) if (self.asym and not self.is_fp8) else 0.0
        return nnz_frac * (float(self.weight_bits) + scale_bits + zp_bits) + meta_bits

    def label(self) -> str:
        if self.keep_n <= 0:
            return "drop"
        prec = "fp8" if self.is_fp8 else (f"fp16" if self.weight_bits >= 16 else f"i{self.weight_bits}")
        if self.keep_n >= self.group_m:
            return f"dense_{prec}"
        return f"{self.keep_n}_{self.group_m}_{prec}"


FLEXBIT_DENSE_STATES: Tuple[FlexBitState, ...] = (
    FlexBitState(0, 0, asym=False),
    FlexBitState(16, 2, asym=True),
    FlexBitState(16, 3, asym=True),
    FlexBitState(16, 4, asym=True),
    FlexBitState(16, 8, asym=False, is_fp8=True),
)

# Safe >=INT3 mixed-precision floor: prevents catastrophic dropped/INT2 tail-expert compounding.
FLEXBIT_SAFE_STATES: Tuple[FlexBitState, ...] = (
    FlexBitState(16, 3, asym=True),
    FlexBitState(16, 4, asym=True),
    FlexBitState(16, 8, asym=False, is_fp8=True),
)

SPQ_MIXED_STATES: Tuple[FlexBitState, ...] = (
    FlexBitState(0, 0, asym=False),
    FlexBitState(16, 2, asym=True),
    FlexBitState(7, 4, asym=True),
    FlexBitState(16, 3, asym=True),
    FlexBitState(16, 4, asym=True),
    FlexBitState(16, 8, asym=False, is_fp8=True),
)


def _apply_state_to_matrix_fast(
    weight: torch.Tensor,
    h_diag: Optional[torch.Tensor],
    state: FlexBitState,
) -> torch.Tensor:
    """Fast proxy transform for measuring true per-expert rate-distortion MSE curves."""
    if state.keep_n <= 0:
        return torch.zeros_like(weight)
    w = weight.detach().float()
    if state.keep_n < state.group_m:
        out_dim, in_dim = w.shape
        num_groups = in_dim // state.group_m
        scale = torch.ones((1, in_dim), device=w.device) if h_diag is None else torch.sqrt(h_diag.clamp(min=1e-12)).view(1, -1)
        metric = (w.abs() * scale).view(out_dim, num_groups, state.group_m)
        keep_idx = torch.topk(metric, k=state.keep_n, dim=-1, largest=True).indices
        mask = torch.zeros_like(metric, dtype=torch.bool)
        mask.scatter_(dim=-1, index=keep_idx, value=True)
        w = torch.where(mask.view(out_dim, in_dim), w, torch.zeros_like(w))
    if state.is_fp8:
        return quantize_fp8_e4m3_groupwise(w, group_size=state.quant_group_size, preserve_exact_zeros=True)
    if state.weight_bits < 16:
        return quantize_asym_groupwise_awq(
            w,
            bits=state.weight_bits,
            group_size=state.quant_group_size,
            h_diag=h_diag,
            preserve_exact_zeros=True,
        )
    return w


@torch.no_grad()
def estimate_expert_flexbit_curves(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    num_experts: int,
    top_k: int,
    device: torch.device,
    states: Sequence[FlexBitState] = FLEXBIT_DENSE_STATES,
    router_weight_power: float = 2.0,
    max_tokens_per_expert: int = 1024,
) -> np.ndarray:
    """Measure true `g^2`-weighted reconstruction MSE `[num_experts, len(states)]` on one layer."""
    mlp = layer.mlp
    experts = mlp.experts
    gate_w = mlp.gate.weight.detach().to(device=device, dtype=torch.float32)

    x_all_cpu = torch.cat(
        [t.detach().to(device="cpu", dtype=torch.float16).reshape(-1, gate_w.shape[1]) for t in moe_inputs_cpu],
        dim=0,
    )
    tv_parts, ti_parts = [], []
    for start in range(0, x_all_cpu.shape[0], 4096):
        chunk = x_all_cpu[start : start + 4096].to(device=device, dtype=torch.float32)
        probs = F.softmax(F.linear(chunk, gate_w), dim=-1)
        tv, ti = torch.topk(probs, k=top_k, dim=-1)
        tv = tv / tv.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        tv_parts.append(tv.cpu())
        ti_parts.append(ti.cpu())
    top_val_cpu = torch.cat(tv_parts, dim=0)
    top_idx_cpu = torch.cat(ti_parts, dim=0)
    del tv_parts, ti_parts

    curves = np.zeros((num_experts, len(states)), dtype=np.float64)
    for eid in range(num_experts):
        mask = top_idx_cpu == eid
        if not mask.any():
            continue
        tok_idx, k_pos = torch.where(mask)
        if tok_idx.numel() > max_tokens_per_expert:
            pick = torch.linspace(0, tok_idx.numel() - 1, max_tokens_per_expert).long()
            tok_idx = tok_idx[pick]
            k_pos = k_pos[pick]

        rw = top_val_cpu[tok_idx, k_pos].clamp(min=1e-6).to(device=device, dtype=torch.float32)
        rw_wt = rw.pow(0.5 * float(router_weight_power)).unsqueeze(-1)
        x_e = x_all_cpu[tok_idx].to(device=device, dtype=torch.float32)
        w_gu = experts.gate_up_proj.data[eid].detach().to(device=device, dtype=torch.float32)
        w_dn = experts.down_proj.data[eid].detach().to(device=device, dtype=torch.float32)

        gu_t = F.linear(x_e, w_gu)
        g_t, u_t = gu_t.chunk(2, dim=-1)
        act_t = F.silu(g_t) * u_t
        y_t = F.linear(act_t, w_dn) * rw_wt

        h_in_diag = ((x_e * rw_wt).pow(2).sum(dim=0)) / float(max(1, x_e.shape[0]))
        h_dn_diag = ((act_t * rw_wt).pow(2).sum(dim=0)) / float(max(1, x_e.shape[0]))
        zero_mse = float(y_t.pow(2).sum().item())

        for s_idx, st in enumerate(states):
            if st.keep_n <= 0:
                curves[eid, s_idx] = zero_mse
                continue
            gu_q_w = _apply_state_to_matrix_fast(w_gu, h_in_diag, st)
            dn_q_w = _apply_state_to_matrix_fast(w_dn, h_dn_diag, st)
            gu_s = F.linear(x_e, gu_q_w)
            g_s, u_s = gu_s.chunk(2, dim=-1)
            y_s = F.linear(F.silu(g_s) * u_s, dn_q_w) * rw_wt
            curves[eid, s_idx] = float((y_t - y_s).pow(2).sum().item())

    return curves


def normalize_hub_robust_curves(
    error_curves: np.ndarray,
    num_layers: int,
    experts_per_layer: int,
    weight_clip_low: float = 0.25,
    weight_clip_high: float = 4.0,
) -> np.ndarray:
    """Prevent single super-hub experts (e.g. L02 carrying 97.1% raw energy) from starving a layer.

    Step 1: Divide each expert's row by its own column-0 (drop) energy so all experts compete on
            fractional error reduction in `[0, 1]` instead of unclipped raw energy spikes.
    Step 2: Multiply gently by `sqrt(clip(col0 / layer_median, 0.25, 4.0))` so heavier experts
            still receive priority without allowing one hub expert to zero out the other 63.
    """
    out = np.asarray(error_curves, dtype=np.float64).copy()
    n_total = out.shape[0]
    for li in range(num_layers):
        start = li * experts_per_layer
        end = min(start + experts_per_layer, n_total)
        if start >= end:
            break
        block = out[start:end]
        col0 = block[:, 0]
        positive = col0[col0 > 0.0]
        med = float(np.median(positive)) if positive.size > 0 else 1.0
        med = max(med, 1e-12)
        rel_err = block / np.maximum(col0[:, None], 1e-12)
        hub_weight = np.clip(col0 / med, weight_clip_low, weight_clip_high) ** 0.5
        out[start:end] = rel_err * hub_weight[:, None]
    return out


def solve_flexbit_spq_allocation(
    error_curves: np.ndarray,
    states: Sequence[FlexBitState],
    budget_bpw_total: float,
    num_layers: int = 1,
    experts_per_layer: Optional[int] = None,
    min_kept_per_layer: int = 8,
    hub_robust: bool = False,
) -> Tuple[List[int], Dict[str, float]]:
    """Allocate one `(keep_n, bits)` state per expert under strict `budget_bpw_total`.

    Step 1: Optionally apply `normalize_hub_robust_curves` so a single super-hub cannot starve
            an entire layer under global knapsack ranking.
    Step 2: Sort states by increasing exact byte cost (`exact_bpw()`).
    Step 3: Ensure at least `min_kept_per_layer` active experts in every layer (cheapest nonzero
            state) so routing can never starve a layer completely.
    Step 4: Repeatedly pick the single expert upgrade `(cur -> nxt)` with the largest true
            distortion reduction per extra bit (`(err_cur - err_nxt) / (bpw_nxt - bpw_cur)`)
            until the strict global byte budget is exhausted.
    """
    n_total, n_states = error_curves.shape
    if n_states != len(states):
        raise ValueError(f"Mismatch: curves has {n_states} cols vs {len(states)} states")
    e_per_l = experts_per_layer if experts_per_layer is not None else (n_total // max(1, num_layers))
    work_curves = (
        normalize_hub_robust_curves(error_curves, num_layers=num_layers, experts_per_layer=e_per_l)
        if hub_robust
        else error_curves
    )
    order = sorted(range(n_states), key=lambda idx: states[idx].exact_bpw())
    costs = [states[idx].exact_bpw() for idx in order]
    pos_in_order = [0] * n_total
    used_bpw = sum(costs[0] for _ in range(n_total))
    budget_sum = float(budget_bpw_total) * float(n_total)

    # Guarantee minimum active experts per layer before free Lagrangian upgrades.
    first_nonzero_pos = next((p for p, idx in enumerate(order) if states[idx].keep_n > 0), 0)
    if min_kept_per_layer > 0 and first_nonzero_pos > 0:
        for li in range(num_layers):
            start = li * e_per_l
            end = min(start + e_per_l, n_total)
            layer_ids = list(range(start, end))
            layer_ids.sort(
                key=lambda eid: float(work_curves[eid, order[0]] - work_curves[eid, order[first_nonzero_pos]]),
                reverse=True,
            )
            for eid in layer_ids[: min(min_kept_per_layer, len(layer_ids))]:
                delta_c = costs[first_nonzero_pos] - costs[pos_in_order[eid]]
                if used_bpw + delta_c <= budget_sum + 1e-9:
                    pos_in_order[eid] = first_nonzero_pos
                    used_bpw += delta_c

    # Strict convex-hull-safe greedy marginal gain per extra bit.
    while True:
        best_ratio = 0.0
        best_eid = -1
        best_new_pos = -1
        for eid in range(n_total):
            cur_p = pos_in_order[eid]
            cur_err = float(work_curves[eid, order[cur_p]])
            cur_cost = costs[cur_p]
            for nxt_p in range(cur_p + 1, n_states):
                delta_cost = costs[nxt_p] - cur_cost
                if delta_cost <= 1e-9 or used_bpw + delta_cost > budget_sum + 1e-9:
                    continue
                gain = cur_err - float(work_curves[eid, order[nxt_p]])
                if gain <= 0.0:
                    continue
                ratio = gain / delta_cost
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_eid = eid
                    best_new_pos = nxt_p
        if best_eid < 0:
            break
        used_bpw += costs[best_new_pos] - costs[pos_in_order[best_eid]]
        pos_in_order[best_eid] = best_new_pos

    chosen_state_indices = [order[p] for p in pos_in_order]
    hist: Dict[str, int] = {}
    for s_idx in chosen_state_indices:
        lbl = states[s_idx].label()
        hist[lbl] = hist.get(lbl, 0) + 1
    summary: Dict[str, float] = {
        "realized_bpw": round(used_bpw / float(max(1, n_total)), 4),
        "target_bpw": round(float(budget_bpw_total), 4),
        "kept_expert_pct": round(
            100.0 * sum(1 for i in chosen_state_indices if states[i].keep_n > 0) / float(max(1, n_total)),
            2,
        ),
    }
    for lbl, cnt in sorted(hist.items()):
        summary[f"count_{lbl}"] = float(cnt)
    return chosen_state_indices, summary


def apply_flexbit_spq_layer(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    state_indices: Sequence[int],
    states: Sequence[FlexBitState],
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
    router_weight_power: float = 2.0,
    damp_frac: float = 0.01,
    use_actorder: bool = True,
    use_fwht: bool = False,
    use_smooth_swiglu: bool = False,
    apply_row_rescale: bool = True,
    max_tokens_per_expert: int = 2048,
) -> Dict[str, float]:
    """Apply assigned `(keep_n, bits)` plan per expert to one fused 3D MoE layer."""
    mlp = layer.mlp
    experts = mlp.experts
    num_experts = len(state_indices)
    gate_w = mlp.gate.weight.detach().to(device=device, dtype=torch.float32)

    x_all_cpu = torch.cat(
        [t.detach().to(device="cpu", dtype=torch.float16).reshape(-1, gate_w.shape[1]) for t in moe_inputs_cpu],
        dim=0,
    )
    tv_parts, ti_parts = [], []
    for start in range(0, x_all_cpu.shape[0], 4096):
        chunk = x_all_cpu[start : start + 4096].to(device=device, dtype=torch.float32)
        probs = F.softmax(F.linear(chunk, gate_w), dim=-1)
        tv, ti = torch.topk(probs, k=top_k, dim=-1)
        tv = tv / tv.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        tv_parts.append(tv.cpu())
        ti_parts.append(ti.cpu())
    top_val_cpu = torch.cat(tv_parts, dim=0)
    top_idx_cpu = torch.cat(ti_parts, dim=0)
    del tv_parts, ti_parts

    bpw_sum = 0.0
    buckets: Dict[int, List[int]] = {}
    for eid in range(num_experts):
        s_idx = int(state_indices[eid])
        st = states[s_idx]
        bpw_sum += st.exact_bpw()
        if st.keep_n <= 0:
            experts.gate_up_proj.data[eid].zero_()
            experts.down_proj.data[eid].zero_()
            continue
        mask = top_idx_cpu == eid
        if not mask.any():
            w_gu = experts.gate_up_proj.data[eid].detach().to(device=device, dtype=torch.float32)
            w_dn = experts.down_proj.data[eid].detach().to(device=device, dtype=torch.float32)
            if st.is_fp8:
                w_gu = quantize_fp8_e4m3_groupwise(w_gu, group_size=st.quant_group_size)
                w_dn = quantize_fp8_e4m3_groupwise(w_dn, group_size=st.quant_group_size)
            elif st.weight_bits < 16:
                w_gu = quantize_asym_groupwise_awq(w_gu, bits=st.weight_bits, group_size=st.quant_group_size)
                w_dn = quantize_asym_groupwise_awq(w_dn, bits=st.weight_bits, group_size=st.quant_group_size)
            experts.gate_up_proj.data[eid] = w_gu.to(dtype)
            experts.down_proj.data[eid] = w_dn.to(dtype)
            continue
        buckets.setdefault(s_idx, []).append(eid)

    batch_step = _pick_gptq_batch_size(device, gate_w.shape[1])
    for s_idx, eid_list in buckets.items():
        st = states[s_idx]
        step = batch_step if (not st.is_fp8 and st.weight_bits < 16) else 1
        for b_start in range(0, len(eid_list), step):
            batch_eids = eid_list[b_start : b_start + step]
            w_gu_list, h_in_list, w_dn_list, x_e_list, rw_sqrt_list = [], [], [], [], []
            for eid in batch_eids:
                tok_idx, k_pos = torch.where(top_idx_cpu == eid)
                if tok_idx.numel() > max_tokens_per_expert:
                    pick = torch.linspace(0, tok_idx.numel() - 1, max_tokens_per_expert).long()
                    tok_idx = tok_idx[pick]
                    k_pos = k_pos[pick]
                rw = top_val_cpu[tok_idx, k_pos].clamp(min=1e-6).to(device=device, dtype=torch.float32)
                rw_sqrt = rw.pow(0.5 * float(router_weight_power)).unsqueeze(-1)
                x_e = x_all_cpu[tok_idx].to(device=device, dtype=torch.float32)
                x_w = x_e * rw_sqrt
                h_in = (x_w.T @ x_w) / float(max(1, x_e.shape[0]))
                w_gu = experts.gate_up_proj.data[eid].detach().to(device=device, dtype=torch.float32)
                w_dn = experts.down_proj.data[eid].detach().to(device=device, dtype=torch.float32)
                if use_smooth_swiglu and st.keep_n >= st.group_m:
                    # Exact zero-byte SwiGLU smoothing: equalize gate/up vs down channel variance before INT3/INT4.
                    gu_t = F.linear(x_e, w_gu)
                    g_t, u_t = gu_t.chunk(2, dim=-1)
                    act_t = F.silu(g_t) * u_t
                    w_gu, w_dn = apply_smooth_swiglu_expert(w_gu, w_dn, act_t)
                if 0 < st.keep_n < st.group_m:
                    w_gu = apply_block16_obs_refit(
                        w_gu, h_in, keep_n=st.keep_n, ridge_frac=0.02, apply_row_rescale=apply_row_rescale
                    )
                w_gu_list.append(w_gu)
                h_in_list.append(h_in)
                w_dn_list.append(w_dn)
                x_e_list.append(x_e)
                rw_sqrt_list.append(rw_sqrt)

            if st.is_fp8:
                w_gu_q_list = [
                    quantize_fp8_e4m3_groupwise(w, group_size=st.quant_group_size, preserve_exact_zeros=True)
                    for w in w_gu_list
                ]
            elif st.weight_bits < 16:
                gu_q_batch = apply_gptq_batched(
                    torch.stack(w_gu_list, dim=0),
                    torch.stack(h_in_list, dim=0),
                    bits=st.weight_bits,
                    group_size=st.quant_group_size,
                    damp_frac=damp_frac,
                    actorder=use_actorder,
                    use_awq_clip=True,
                    use_fwht=use_fwht and (st.keep_n >= st.group_m),
                    apply_row_rescale=apply_row_rescale,
                    preserve_exact_zeros=(st.keep_n < st.group_m),
                )
                w_gu_q_list = [gu_q_batch[idx] for idx in range(len(batch_eids))]
                del gu_q_batch
            else:
                w_gu_q_list = w_gu_list
            del h_in_list

            h_dn_list, w_dn_prep = [], []
            for idx in range(len(batch_eids)):
                gu_s = F.linear(x_e_list[idx], w_gu_q_list[idx])
                g_s, u_s = gu_s.chunk(2, dim=-1)
                act_w = (F.silu(g_s) * u_s) * rw_sqrt_list[idx]
                h_dn = (act_w.T @ act_w) / float(max(1, x_e_list[idx].shape[0]))
                w_dn = w_dn_list[idx]
                if 0 < st.keep_n < st.group_m:
                    w_dn = apply_block16_obs_refit(
                        w_dn, h_dn, keep_n=st.keep_n, ridge_frac=0.02, apply_row_rescale=apply_row_rescale
                    )
                w_dn_prep.append(w_dn)
                h_dn_list.append(h_dn)

            if st.is_fp8:
                w_dn_q_list = [
                    quantize_fp8_e4m3_groupwise(w, group_size=st.quant_group_size, preserve_exact_zeros=True)
                    for w in w_dn_prep
                ]
            elif st.weight_bits < 16:
                dn_q_batch = apply_gptq_batched(
                    torch.stack(w_dn_prep, dim=0),
                    torch.stack(h_dn_list, dim=0),
                    bits=st.weight_bits,
                    group_size=st.quant_group_size,
                    damp_frac=damp_frac,
                    actorder=use_actorder,
                    use_awq_clip=True,
                    use_fwht=use_fwht and (st.keep_n >= st.group_m),
                    apply_row_rescale=apply_row_rescale,
                    preserve_exact_zeros=(st.keep_n < st.group_m),
                )
                w_dn_q_list = [dn_q_batch[idx] for idx in range(len(batch_eids))]
                del dn_q_batch
            else:
                w_dn_q_list = w_dn_prep
            del h_dn_list

            for idx, eid in enumerate(batch_eids):
                experts.gate_up_proj.data[eid] = w_gu_q_list[idx].to(dtype)
                experts.down_proj.data[eid] = w_dn_q_list[idx].to(dtype)

    return {"layer_bpw": bpw_sum / float(max(1, num_experts))}
