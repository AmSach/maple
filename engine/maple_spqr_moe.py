"""MAPLE-SpQR-MoE: Router-Weighted `g^2` Sparse FP16 Outlier Preservation + GPTQ/AWQ/FWHT.

Keeps the tiny fraction (`outlier_frac`, e.g. `0.5%-1.0%`) of weights with the highest
Hessian-weighted quantization sensitivity `(w - q)^2 * diag(H)` (or `(w - q)^2 / H_inv_jj`
when Cholesky inverse is available) in exact FP16 while compressing the remaining `99%+`
weights with `SmoothSwiGLU + FWHT + g^2-GPTQ` (`INT2` / `INT3` / `INT4`).

Strict byte-honest accounting (`compute_spqr_effective_bpw`):
  - Quantized base payload: `weight_bits`
  - Group-64 FP16 scale: `16.0 / group_size`
  - Group-64 asymmetric zero-point: `weight_bits / group_size` (if `asym=True`)
  - Sparse FP16 outlier store (CSR-style: 16-bit FP16 value + 16-bit column index per entry,
    plus `32.0 / in_dim` row-pointer amortized bits):
    `outlier_frac * 32.0 + 32.0 / in_dim` bits per original weight.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from maple_gptq_awq import (
    _pick_gptq_batch_size,
    apply_gptq_batched,
    apply_gptq_matrix,
    apply_smooth_swiglu_expert,
    quantize_asym_groupwise_awq,
)


@dataclass(frozen=True)
class SpqrByteSummary:
    """Exact storage footprint for a weight matrix compressed with SpQR outliers."""

    effective_bpw: float
    base_payload_bpw: float
    scale_and_zp_bpw: float
    outlier_fp16_bpw: float
    outlier_frac: float


def compute_spqr_effective_bpw(
    weight_bits: int,
    outlier_frac: float,
    group_size: int = 64,
    in_dim: int = 2048,
    asym: bool = True,
) -> SpqrByteSummary:
    """Compute exact bits per original weight including CSR FP16 outlier value + col-idx bits."""
    base_bpw = float(weight_bits)
    scale_bpw = 16.0 / float(max(1, group_size))
    zp_bpw = (float(weight_bits) / float(max(1, group_size))) if asym else 0.0
    # Each sparse outlier stores 16-bit value + 16-bit col index (for in_dim <= 65536).
    row_ptr_bpw = 32.0 / float(max(1, in_dim))
    outlier_bpw = max(0.0, float(outlier_frac)) * 32.0 + (row_ptr_bpw if outlier_frac > 0.0 else 0.0)
    return SpqrByteSummary(
        effective_bpw=round(base_bpw + scale_bpw + zp_bpw + outlier_bpw, 4),
        base_payload_bpw=round(base_bpw, 4),
        scale_and_zp_bpw=round(scale_bpw + zp_bpw, 4),
        outlier_fp16_bpw=round(outlier_bpw, 4),
        outlier_frac=round(float(outlier_frac), 6),
    )


def apply_spqr_matrix(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    bits: int = 3,
    group_size: int = 64,
    outlier_frac: float = 0.005,
    damp_frac: float = 0.01,
    use_actorder: bool = True,
    use_fwht: bool = False,
    apply_row_rescale: bool = False,
) -> Tuple[torch.Tensor, int]:
    """Compress `[out_dim, in_dim]` weight with `g^2-GPTQ` + exact FP16 sparse outliers.

    Step 1: Quantize `weight` into `w_q` with `apply_gptq_matrix` (`use_awq_clip=True`).
    Step 2: Score every entry's Hessian-weighted error:
              `sensitivity[i, j] = (w_orig[i, j] - w_q[i, j])^2 * h_diag[j]`
            (or divided by `diag(H_inv)` when SPD inverse succeeds cleanly).
    Step 3: Restore the top `ceil(outlier_frac * numel)` entries to exact FP16 `w_orig`.
    Returns `(compressed_weight, num_outliers_preserved)`.
    """
    orig_dtype = weight.dtype
    w_orig = weight.detach().float()
    out_dim, in_dim = w_orig.shape
    device = w_orig.device

    h_sym = 0.5 * (hessian.detach().float() + hessian.detach().float().T).to(device)
    # Step 1: Identify exact FP16 outlier coordinates BEFORE GPTQ so spikes never blow up
    # the per-group quantization scale or smear large residuals into neighboring normal weights.
    num_outliers = int(round(max(0.0, float(outlier_frac)) * float(w_orig.numel())))
    num_outliers = min(max(0, num_outliers), int(w_orig.numel()))

    diag_h = torch.clamp(h_sym.diagonal(), min=1e-10)
    mean_d = max(float(diag_h.mean().item()), 1e-10)
    try:
        idx = torch.arange(in_dim, device=device)
        h_reg = h_sym.clone()
        h_reg[idx, idx] += max(float(damp_frac), 0.01) * mean_d
        chol = torch.linalg.cholesky(h_reg)
        h_inv_diag = torch.clamp(torch.cholesky_inverse(chol).diagonal(), min=1e-10)
        col_weight = 1.0 / h_inv_diag
    except RuntimeError:
        col_weight = diag_h

    w_for_gptq = w_orig.clone()
    outlier_idx = None
    w_orig_fp16_flat = w_orig.to(torch.float16).float().reshape(-1)
    if num_outliers > 0:
        # Fast pre-quantization proxy to spot outliers that hurt Hessian-weighted error most.
        w_pre_q = quantize_asym_groupwise_awq(
            w_orig, bits=bits, group_size=group_size, h_diag=diag_h, preserve_exact_zeros=False
        ).float()
        sensitivity = (w_orig - w_pre_q).pow(2) * col_weight.view(1, -1)
        outlier_idx = torch.topk(sensitivity.reshape(-1), k=num_outliers, largest=True).indices
        # Zero outlier slots inside GPTQ input so remaining 99% get tight, crisp quantization bins.
        # (Use a flat copy without mutating w_orig so final restoration stays exact.)
        flat_clean = w_for_gptq.reshape(-1)
        flat_clean[outlier_idx] = 0.0
        w_for_gptq = flat_clean.view(out_dim, in_dim)

    # Step 2: Quantize the outlier-free base matrix with FWHT + g^2-GPTQ + AWQ clip search.
    w_q = apply_gptq_matrix(
        w_for_gptq,
        h_sym,
        bits=bits,
        group_size=group_size,
        damp_frac=damp_frac,
        actorder=use_actorder,
        use_awq_clip=True,
        use_fwht=use_fwht,
        apply_row_rescale=apply_row_rescale,
        preserve_exact_zeros=(num_outliers == 0),
    ).float()

    # Step 3: Add exact FP16 sparse residual onto base matrix (matches runtime y = Q_base(x) + W_sparse @ x).
    # Using += preserves rotated quantization error-feedback carried at outlier slots instead of overwriting it.
    if outlier_idx is not None:
        w_out = w_q.reshape(-1).clone()
        w_out[outlier_idx] += w_orig_fp16_flat[outlier_idx]
        return w_out.view(out_dim, in_dim).to(orig_dtype), num_outliers
    return w_q.to(orig_dtype), 0


def apply_maple_spqr_moe_layer(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    num_experts: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
    bits: int = 3,
    group_size: int = 64,
    outlier_frac: float = 0.005,
    router_weight_power: float = 2.0,
    damp_frac: float = 0.01,
    use_actorder: bool = True,
    use_fwht: bool = False,
    use_smooth_swiglu: bool = True,
    apply_row_rescale: bool = False,
    recompute_down_hessian: bool = True,
    max_tokens_per_expert: int = 2048,
) -> Dict[str, float]:
    """Compress one `transformers 5.24.1` fused 3D MoE layer using `MAPLE-SpQR-MoE`."""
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

    total_outliers = 0
    total_params = 0
    zero_mse_sum = 0.0
    post_mse_sum = 0.0
    touched = 0

    def _prepare_spqr_input(
        w_orig: torch.Tensor,
        h_sym: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, int]:
        out_d, in_d = w_orig.shape
        n_out = min(max(0, int(round(max(0.0, float(outlier_frac)) * float(w_orig.numel())))), int(w_orig.numel()))
        w_fp16_flat = w_orig.to(torch.float16).float().reshape(-1)
        if n_out <= 0:
            return w_orig.clone(), None, w_fp16_flat, 0
        diag_h = torch.clamp(h_sym.diagonal(), min=1e-10)
        mean_d = max(float(diag_h.mean().item()), 1e-10)
        try:
            idx = torch.arange(in_d, device=w_orig.device)
            h_reg = h_sym.clone()
            h_reg[idx, idx] += max(float(damp_frac), 0.01) * mean_d
            chol = torch.linalg.cholesky(h_reg)
            col_weight = 1.0 / torch.clamp(torch.cholesky_inverse(chol).diagonal(), min=1e-10)
        except RuntimeError:
            col_weight = diag_h
        w_pre_q = quantize_asym_groupwise_awq(
            w_orig, bits=bits, group_size=group_size, h_diag=diag_h, preserve_exact_zeros=False
        ).float()
        sensitivity = (w_orig - w_pre_q).pow(2) * col_weight.view(1, -1)
        out_idx = torch.topk(sensitivity.reshape(-1), k=n_out, largest=True).indices
        flat_clean = w_orig.clone().reshape(-1)
        flat_clean[out_idx] = 0.0
        return flat_clean.view(out_d, in_d), out_idx, w_fp16_flat, n_out

    active_eids = []
    for eid in range(num_experts):
        mask = top_idx_cpu == eid
        w_gu_orig = experts.gate_up_proj.data[eid].detach().to(device=device, dtype=torch.float32)
        w_dn_orig = experts.down_proj.data[eid].detach().to(device=device, dtype=torch.float32)
        total_params += int(w_gu_orig.numel() + w_dn_orig.numel())
        if not mask.any():
            experts.gate_up_proj.data[eid] = quantize_asym_groupwise_awq(
                w_gu_orig, bits=bits, group_size=group_size
            ).to(dtype)
            experts.down_proj.data[eid] = quantize_asym_groupwise_awq(
                w_dn_orig, bits=bits, group_size=group_size
            ).to(dtype)
        else:
            active_eids.append(eid)

    batch_step = _pick_gptq_batch_size(device, gate_w.shape[1])
    for b_start in range(0, len(active_eids), batch_step):
        batch_eids = active_eids[b_start : b_start + batch_step]
        gu_clean_list, gu_meta_list, h_in_list = [], [], []
        dn_work_list, x_e_list, rw_list, rw_sqrt_list, act_t_list, y_t_list = [], [], [], [], [], []
        for eid in batch_eids:
            tok_idx, k_pos = torch.where(top_idx_cpu == eid)
            if tok_idx.numel() > max_tokens_per_expert:
                pick = torch.linspace(0, tok_idx.numel() - 1, max_tokens_per_expert).long()
                tok_idx = tok_idx[pick]
                k_pos = k_pos[pick]

            rw = top_val_cpu[tok_idx, k_pos].clamp(min=1e-6).to(device=device, dtype=torch.float32)
            rw_sqrt = rw.pow(0.5 * float(router_weight_power)).unsqueeze(-1)
            x_e = x_all_cpu[tok_idx].to(device=device, dtype=torch.float32)
            w_gu_orig = experts.gate_up_proj.data[eid].detach().to(device=device, dtype=torch.float32)
            w_dn_orig = experts.down_proj.data[eid].detach().to(device=device, dtype=torch.float32)

            gu_t = F.linear(x_e, w_gu_orig)
            g_t, u_t = gu_t.chunk(2, dim=-1)
            act_t = F.silu(g_t) * u_t
            y_t = F.linear(act_t, w_dn_orig) * rw.unsqueeze(-1)
            if use_smooth_swiglu:
                w_gu_work, w_dn_work = apply_smooth_swiglu_expert(w_gu_orig, w_dn_orig, act_t)
            else:
                w_gu_work, w_dn_work = w_gu_orig, w_dn_orig

            x_w = x_e * rw_sqrt
            h_in = (x_w.T @ x_w) / float(max(1, x_e.shape[0]))
            h_in_sym = 0.5 * (h_in + h_in.T)
            w_clean, out_idx, w_fp16_flat, n_out = _prepare_spqr_input(w_gu_work, h_in_sym)
            gu_clean_list.append(w_clean)
            gu_meta_list.append((out_idx, w_fp16_flat, n_out))
            h_in_list.append(h_in_sym)
            dn_work_list.append(w_dn_work)
            x_e_list.append(x_e)
            rw_list.append(rw)
            rw_sqrt_list.append(rw_sqrt)
            act_t_list.append(act_t)
            y_t_list.append(y_t)

        gu_q_batch = apply_gptq_batched(
            torch.stack(gu_clean_list, dim=0),
            torch.stack(h_in_list, dim=0),
            bits=bits,
            group_size=group_size,
            damp_frac=damp_frac,
            actorder=use_actorder,
            use_awq_clip=True,
            use_fwht=use_fwht,
            apply_row_rescale=apply_row_rescale,
            preserve_exact_zeros=(outlier_frac <= 0.0),
        ).float()
        del gu_clean_list, h_in_list

        w_gu_q_list = []
        dn_clean_list, dn_meta_list, h_dn_list = [], [], []
        for idx in range(len(batch_eids)):
            out_idx, w_fp16_flat, n_out_gu = gu_meta_list[idx]
            w_gu_q = gu_q_batch[idx]
            if out_idx is not None:
                flat = w_gu_q.reshape(-1).clone()
                # Additive CSR residual: preserves GPTQ/FWHT error feedback at outlier coordinates.
                flat[out_idx] += w_fp16_flat[out_idx]
                w_gu_q = flat.view_as(w_gu_q)
            w_gu_q_list.append(w_gu_q)
            total_outliers += n_out_gu

            if recompute_down_hessian or use_smooth_swiglu:
                gu_q = F.linear(x_e_list[idx], w_gu_q)
                g_q, u_q = gu_q.chunk(2, dim=-1)
                act_q = F.silu(g_q) * u_q
            else:
                act_q = act_t_list[idx]
            act_w = act_q * rw_sqrt_list[idx]
            h_dn = (act_w.T @ act_w) / float(max(1, x_e_list[idx].shape[0]))
            h_dn_sym = 0.5 * (h_dn + h_dn.T)
            w_clean_dn, out_idx_dn, w_fp16_dn, n_out_dn = _prepare_spqr_input(dn_work_list[idx], h_dn_sym)
            dn_clean_list.append(w_clean_dn)
            dn_meta_list.append((out_idx_dn, w_fp16_dn, n_out_dn))
            h_dn_list.append(h_dn_sym)
        del gu_q_batch, gu_meta_list

        dn_q_batch = apply_gptq_batched(
            torch.stack(dn_clean_list, dim=0),
            torch.stack(h_dn_list, dim=0),
            bits=bits,
            group_size=group_size,
            damp_frac=damp_frac,
            actorder=use_actorder,
            use_awq_clip=True,
            use_fwht=use_fwht,
            apply_row_rescale=apply_row_rescale,
            preserve_exact_zeros=(outlier_frac <= 0.0),
        ).float()
        del dn_clean_list, h_dn_list

        for idx, eid in enumerate(batch_eids):
            out_idx_dn, w_fp16_dn, n_out_dn = dn_meta_list[idx]
            w_dn_q = dn_q_batch[idx]
            if out_idx_dn is not None:
                flat = w_dn_q.reshape(-1).clone()
                # Additive CSR residual: preserves GPTQ/FWHT error feedback at outlier coordinates.
                flat[out_idx_dn] += w_fp16_dn[out_idx_dn]
                w_dn_q = flat.view_as(w_dn_q)
            total_outliers += n_out_dn

            w_gu_q = w_gu_q_list[idx]
            experts.gate_up_proj.data[eid] = w_gu_q.to(dtype)
            experts.down_proj.data[eid] = w_dn_q.to(dtype)

            gu_s = F.linear(x_e_list[idx], w_gu_q)
            g_s, u_s = gu_s.chunk(2, dim=-1)
            y_s = F.linear(F.silu(g_s) * u_s, w_dn_q) * rw_list[idx].unsqueeze(-1)
            zero_mse_sum += float(y_t_list[idx].pow(2).mean().item())
            post_mse_sum += float((y_t_list[idx] - y_s).pow(2).mean().item())
            touched += 1

    realized_frac = float(total_outliers) / float(max(1, total_params))
    byte_info = compute_spqr_effective_bpw(
        weight_bits=bits,
        outlier_frac=realized_frac,
        group_size=group_size,
        in_dim=gate_w.shape[1],
        asym=True,
    )
    return {
        "experts_touched": float(touched),
        "outlier_frac": realized_frac,
        "effective_bpw": byte_info.effective_bpw,
        "relative_output_mse": post_mse_sum / max(zero_mse_sum, 1e-12),
    }
