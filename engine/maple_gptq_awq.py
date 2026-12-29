"""MAPLE-GPTQ-AWQ: Router-Weighted `g^2` GPTQ + Asymmetric Clip Search + FP8 E4M3 + FWHT.

Built directly for `transformers 5.24.1` fused 3D MoE tensors (`gate_up_proj` `[E, 2*d_ff, d_model]`,
`down_proj` `[E, d_model, d_ff]`) with strict zero-hidden-byte accounting:
  1. `fwht_last_dim`: orthonormal Fast Walsh-Hadamard Transform (`H H^T = I`) for power-of-2
     dimensions, spreading outlier channels across coordinates before `INT2`/`INT3` quantization.
  2. `quantize_fp8_e4m3_groupwise`: exact simulated `FP8 E4M3` (`8.0 bpw` + group scale bits).
  3. `search_asym_clip_params`: activation-weighted asymmetric clip-grid search optimizing
     `(scale, zero_point)` under `diag(H)` MSE instead of naive min/max RTN.
  4. `apply_gptq_matrix`: exact block-Cholesky `GPTQ` with optional `actorder` permutation,
     asymmetric `INT2/INT3/INT4/INT8` clip search, optional `FWHT`, and zero-byte row rescale.
  5. `apply_maple_gptq_awq_layer`: applies router-weighted `g^2` GPTQ/AWQ/FP8 across one MoE
     layer with post-`gate_up` Hessian refresh on `down_proj`.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from maple_flexnm_plus import apply_row_energy_rescale


def fwht_last_dim(tensor: torch.Tensor) -> torch.Tensor:
    """Apply orthonormal Fast Walsh-Hadamard Transform along the last (power-of-2) dimension."""
    orig_shape = tensor.shape
    dim = int(orig_shape[-1])
    if dim <= 1 or (dim & (dim - 1)) != 0:
        raise ValueError(f"FWHT requires power-of-2 last dimension, got {dim}")
    work = tensor.float().reshape(-1, dim).clone()
    stride = 1
    while stride < dim:
        reshaped = work.view(-1, dim // (2 * stride), 2, stride)
        left = reshaped[:, :, 0, :].clone()
        right = reshaped[:, :, 1, :].clone()
        reshaped[:, :, 0, :] = left + right
        reshaped[:, :, 1, :] = left - right
        stride *= 2
    work.mul_(1.0 / math.sqrt(float(dim)))
    return work.view(orig_shape)


def quantize_fp8_e4m3_groupwise(
    weight: torch.Tensor,
    group_size: int = 64,
    preserve_exact_zeros: bool = True,
) -> torch.Tensor:
    """Fake-quantize `weight` into IEEE-style `FP8 E4M3` per `group_size` input columns."""
    orig_dtype = weight.dtype
    w_fp32 = weight.detach().float()
    out_dim, in_dim = w_fp32.shape
    if group_size <= 0 or in_dim % group_size != 0:
        group_size = in_dim
    max_e4m3 = 448.0
    w_grp = w_fp32.view(out_dim, in_dim // group_size, group_size)
    max_abs = w_grp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / max_e4m3
    scaled = torch.clamp(w_grp / scale, -max_e4m3, max_e4m3)

    if hasattr(torch, "float8_e4m3fn"):
        quant_vals = scaled.to(torch.float8_e4m3fn).float()
    else:
        # Software E4M3 fallback (3 mantissa bits with exponent clamping).
        abs_s = scaled.abs().clamp(min=1e-12)
        exp = torch.floor(torch.log2(abs_s)).clamp(min=-9.0, max=8.0)
        step = torch.pow(2.0, exp - 3.0)
        quant_vals = torch.sign(scaled) * torch.round(abs_s / step) * step
        quant_vals = torch.where(scaled.abs() < 1e-10, torch.zeros_like(quant_vals), quant_vals)

    w_q = (quant_vals * scale).view(out_dim, in_dim)
    if preserve_exact_zeros:
        w_q = torch.where(w_fp32 == 0.0, torch.zeros_like(w_q), w_q)
    return w_q.to(orig_dtype)


def search_asym_clip_params(
    w_group: torch.Tensor,
    bits: int,
    h_diag_group: Optional[torch.Tensor] = None,
    shrink_grid: Sequence[float] = (1.00, 0.94, 0.88, 0.82, 0.76),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Find activation-weighted asymmetric `(scale, zero_point)` per row inside one group.

    Step 1: Evaluate shrink factors `s` around `[min, max]` per row so single extreme outliers
            cannot flatten all remaining weights into 2 quantization bins (critical for INT2/INT3).
    Step 2: Weight squared reconstruction error by `h_diag_group` so high-energy channels win.
    """
    q_max = float((1 << bits) - 1)
    w_f = w_group.float()
    row_min = w_f.amin(dim=-1, keepdim=True)
    row_max = w_f.amax(dim=-1, keepdim=True)
    mid = 0.5 * (row_min + row_max)
    half = 0.5 * (row_max - row_min).clamp(min=1e-8)

    if h_diag_group is None:
        h_wt = torch.ones((1, w_f.shape[-1]), dtype=torch.float32, device=w_f.device)
    else:
        h_wt = torch.clamp(h_diag_group.float(), min=1e-8).view(1, -1)

    best_err = torch.full((w_f.shape[0], 1), float("inf"), dtype=torch.float32, device=w_f.device)
    best_scale = ((2.0 * half) / q_max).clamp(min=1e-8)
    best_zero = torch.clamp(torch.round(-row_min / best_scale), 0.0, q_max)

    for shrink in shrink_grid:
        lo = mid - float(shrink) * half
        hi = mid + float(shrink) * half
        scale = ((hi - lo) / q_max).clamp(min=1e-8)
        zero = torch.clamp(torch.round(-lo / scale), 0.0, q_max)
        q_int = torch.clamp(torch.round(w_f / scale + zero), 0.0, q_max)
        w_rec = (q_int - zero) * scale
        err = ((w_f - w_rec).pow(2) * h_wt).sum(dim=-1, keepdim=True)
        improved = err < best_err
        best_err = torch.where(improved, err, best_err)
        best_scale = torch.where(improved, scale, best_scale)
        best_zero = torch.where(improved, zero, best_zero)

    return best_scale, best_zero


def quantize_asym_groupwise_awq(
    weight: torch.Tensor,
    bits: int,
    group_size: int = 64,
    h_diag: Optional[torch.Tensor] = None,
    preserve_exact_zeros: bool = True,
) -> torch.Tensor:
    """Fake-quantize `weight` using AWQ activation-weighted asymmetric clip search."""
    if bits >= 16:
        return weight.clone()
    orig_dtype = weight.dtype
    w_f = weight.detach().float()
    out_dim, in_dim = w_f.shape
    if group_size <= 0 or in_dim % group_size != 0:
        group_size = in_dim
    q_max = float((1 << bits) - 1)
    w_out = torch.empty_like(w_f)
    for col_start in range(0, in_dim, group_size):
        col_end = col_start + group_size
        h_g = None if h_diag is None else h_diag[col_start:col_end].to(w_f.device)
        scale, zero = search_asym_clip_params(w_f[:, col_start:col_end], bits=bits, h_diag_group=h_g)
        q_int = torch.clamp(torch.round(w_f[:, col_start:col_end] / scale + zero), 0.0, q_max)
        w_out[:, col_start:col_end] = (q_int - zero) * scale
    if preserve_exact_zeros:
        w_out = torch.where(w_f == 0.0, torch.zeros_like(w_out), w_out)
    return w_out.to(orig_dtype)


def apply_gptq_matrix(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    bits: int = 4,
    group_size: int = 64,
    damp_frac: float = 0.01,
    block_size: int = 128,
    actorder: bool = True,
    use_awq_clip: bool = True,
    use_fwht: bool = False,
    apply_row_rescale: bool = True,
    preserve_exact_zeros: bool = True,
) -> torch.Tensor:
    """Quantize `[out_dim, in_dim]` weight using Cholesky `GPTQ` with `g^2`-weighted Hessian.

    Step 1: Optionally rotate both `W` and `H` with orthonormal Fast Walsh-Hadamard Transform
            (`W' = W H_walsh`, `H' = H_walsh H H_walsh^T`) so outlier weights smear evenly.
    Step 2: When `actorder=True`, sort input columns by descending `diag(H)` so the highest-
            sensitivity channels quantize first and absorb error into low-sensitivity columns.
    Step 3: Compute damped Cholesky inverse `H_inv`, quantize columns in `block_size` chunks
            with lazy rank-update error compensation, un-permute, and optionally undo `FWHT`
            (exact lossless simulation of runtime `FWHT(x)` activation rotation!).
    Step 4: Optionally apply zero-byte per-row scalar energy restoration (`RowRescale`).
    """
    if bits >= 16:
        return weight.clone()
    orig_dtype = weight.dtype
    w_orig = weight.detach().float()
    out_dim, in_dim = w_orig.shape
    device = w_orig.device

    h_sym = 0.5 * (hessian.detach().float() + hessian.detach().float().T).to(device)
    if preserve_exact_zeros:
        orig_zero_mask = w_orig == 0.0
    else:
        orig_zero_mask = None

    # Optional FWHT rotation (requires power-of-2 in_dim; skip gracefully otherwise).
    did_fwht = False
    w_work = w_orig.clone()
    h_work = h_sym.clone()
    if use_fwht and in_dim > 1 and (in_dim & (in_dim - 1)) == 0:
        w_work = fwht_last_dim(w_work)
        h_tmp = fwht_last_dim(h_work)
        h_work = fwht_last_dim(h_tmp.T).T
        h_work = 0.5 * (h_work + h_work.T)
        did_fwht = True

    diag_h = torch.clamp(h_work.diagonal(), min=0.0)
    dead = diag_h <= 1e-12
    h_work = h_work.clone()
    h_work[dead, dead] = 1.0
    w_work[:, dead] = 0.0

    # Keep group quantization parameters aligned cleanly in original column order when actorder is off;
    # with actorder, permute columns by decreasing diagonal Hessian energy.
    if actorder:
        perm = torch.argsort(diag_h, descending=True)
        inv_perm = torch.argsort(perm)
        w_perm = w_work[:, perm].clone()
        h_perm = h_work[perm][:, perm].clone()
        diag_perm = diag_h[perm]
    else:
        perm = None
        inv_perm = None
        w_perm = w_work.clone()
        h_perm = h_work.clone()
        diag_perm = diag_h

    mean_diag = max(float(h_perm.diagonal().mean().item()), 1e-8)
    damp = max(float(damp_frac) * mean_diag, 1e-8)
    idx_all = torch.arange(in_dim, device=device)
    h_perm[idx_all, idx_all] += damp

    # Damped Cholesky inverse for exact GPTQ error feedback.
    try:
        chol = torch.linalg.cholesky(h_perm)
        h_inv_lower = torch.cholesky_inverse(chol)
        h_inv_upper = torch.linalg.cholesky(h_inv_lower, upper=True)
    except RuntimeError:
        h_perm[idx_all, idx_all] += damp * 10.0
        chol = torch.linalg.cholesky(h_perm)
        h_inv_lower = torch.cholesky_inverse(chol)
        h_inv_upper = torch.linalg.cholesky(h_inv_lower, upper=True)

    q_max = float((1 << bits) - 1)
    eff_gs = group_size if (group_size > 0 and in_dim % group_size == 0) else in_dim
    shrink_grid = (1.00, 0.94, 0.88, 0.82, 0.76) if use_awq_clip else (1.00,)
    q_out = torch.zeros_like(w_perm)

    # Track per-group (scale, zero_point) dynamically right as each group begins.
    cur_scale: Optional[torch.Tensor] = None
    cur_zero: Optional[torch.Tensor] = None
    cur_grp_id = -1

    for blk_start in range(0, in_dim, block_size):
        blk_end = min(blk_start + block_size, in_dim)
        w_blk = w_perm[:, blk_start:blk_end].clone()
        h_inv_blk = h_inv_upper[blk_start:blk_end, blk_start:blk_end]
        err_blk = torch.zeros_like(w_blk)

        for local_j in range(blk_end - blk_start):
            col_j = blk_start + local_j
            grp_id = col_j // eff_gs
            if grp_id != cur_grp_id:
                cur_grp_id = grp_id
                g_end = min((grp_id + 1) * eff_gs, in_dim)
                # Refresh active block view for columns inside current block.
                w_grp_slice = w_blk[:, local_j : min(g_end - blk_start, blk_end - blk_start)]
                if col_j + w_grp_slice.shape[1] < g_end:
                    w_grp_full = torch.cat(
                        [w_grp_slice, w_perm[:, blk_end:g_end]], dim=1
                    )
                else:
                    w_grp_full = w_grp_slice
                cur_scale, cur_zero = search_asym_clip_params(
                    w_grp_full,
                    bits=bits,
                    h_diag_group=diag_perm[col_j:g_end],
                    shrink_grid=shrink_grid,
                )

            w_col = w_blk[:, local_j : local_j + 1]
            d_jj = max(float(h_inv_blk[local_j, local_j].item()), 1e-8)
            q_int = torch.clamp(torch.round(w_col / cur_scale + cur_zero), 0.0, q_max)
            q_col = (q_int - cur_zero) * cur_scale
            q_out[:, col_j : col_j + 1] = q_col

            err_col = (w_col - q_col) / d_jj
            err_blk[:, local_j : local_j + 1] = err_col
            if local_j + 1 < blk_end - blk_start:
                w_blk[:, local_j + 1 :] -= err_col @ h_inv_blk[local_j : local_j + 1, local_j + 1 :]

        if blk_end < in_dim:
            w_perm[:, blk_end:] -= err_blk @ h_inv_upper[blk_start:blk_end, blk_end:]

    if inv_perm is not None:
        q_final = q_out[:, inv_perm]
    else:
        q_final = q_out

    if did_fwht:
        # Inverse orthonormal FWHT is identical to forward FWHT (self-adjoint involution).
        q_final = fwht_last_dim(q_final)

    if orig_zero_mask is not None and not did_fwht:
        q_final = torch.where(orig_zero_mask, torch.zeros_like(q_final), q_final)

    if apply_row_rescale:
        q_final = apply_row_energy_rescale(
            q_final,
            w_orig,
            h_sym,
            ridge_frac=max(damp_frac, 0.01),
            s_min=0.80,
            s_max=1.30,
        )
    return q_final.to(orig_dtype)


def apply_smooth_swiglu_expert(
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    act_e: torch.Tensor,
    alpha: float = 0.5,
    scale_min: float = 0.25,
    scale_max: float = 4.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact zero-cost `SmoothSwiGLU` migration between `up_proj` rows and `down_proj` columns.

    Mathematical identity (strictly exact because `silu(W_gate x) * (W_up x)` is linear in `W_up`):
      `up_new[m, :]   = up[m, :] / s_m`
      `down_new[:, m] = down[:, m] * s_m`
      `down_new @ (silu(gate x) * (up_new x)) == down @ (silu(gate x) * (up x))`
    Choosing `s_m = (max|act_m|^alpha) / (max|down[:, m]|^(1 - alpha))` flattens SwiGLU
    channel outliers before `INT2/INT3/INT4` quantization with zero extra bytes or FLOPs.
    """
    d_ff = int(w_down.shape[1])
    gu_new = w_gate_up.detach().float().clone()
    dn_new = w_down.detach().float().clone()
    act_max = act_e.detach().float().abs().amax(dim=0).clamp(min=1e-6)
    dn_max = dn_new.abs().amax(dim=0).clamp(min=1e-6)
    scales = (act_max.pow(alpha) / dn_max.pow(1.0 - alpha)).clamp(min=scale_min, max=scale_max)
    gu_new[d_ff : 2 * d_ff, :] /= scales.unsqueeze(1)
    dn_new *= scales.unsqueeze(0)
    return gu_new, dn_new


def apply_maple_gptq_awq_layer(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    num_experts: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
    bits: int = 4,
    group_size: int = 64,
    mode: str = "gptq_awq",
    router_weight_power: float = 2.0,
    damp_frac: float = 0.01,
    use_actorder: bool = True,
    use_fwht: bool = False,
    use_smooth_swiglu: bool = False,
    apply_row_rescale: bool = True,
    recompute_down_hessian: bool = True,
    max_tokens_per_expert: int = 2048,
) -> Dict[str, float]:
    """Quantize one `transformers 5.24.1` MoE layer (`gate_up_proj`, `down_proj`) with `g^2` weighting.

    Supported `mode` values:
      - `"fp8"`: simulated `FP8 E4M3` per `group_size` input columns.
      - `"awq"`: activation-weighted asymmetric clip search (fast, no Cholesky).
      - `"gptq_awq"`: full router-weighted `g^2` GPTQ + asymmetric clip search (+ optional `FWHT`).
    """
    mlp = layer.mlp
    experts = mlp.experts
    gate_w = mlp.gate.weight.detach().to(device=device, dtype=torch.float32)

    # Keep full calibration buffer on CPU (~512 MiB saved on tight 15 GiB GPUs); stream routing chunks.
    x_all_cpu = torch.cat(
        [t.detach().to(device="cpu", dtype=torch.float16).reshape(-1, gate_w.shape[1]) for t in moe_inputs_cpu],
        dim=0,
    )
    top_val_parts: List[torch.Tensor] = []
    top_idx_parts: List[torch.Tensor] = []
    for start in range(0, x_all_cpu.shape[0], 4096):
        chunk = x_all_cpu[start : start + 4096].to(device=device, dtype=torch.float32)
        probs = F.softmax(F.linear(chunk, gate_w), dim=-1)
        tv, ti = torch.topk(probs, k=top_k, dim=-1)
        tv = tv / tv.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        top_val_parts.append(tv.cpu())
        top_idx_parts.append(ti.cpu())
    top_val_cpu = torch.cat(top_val_parts, dim=0)
    top_idx_cpu = torch.cat(top_idx_parts, dim=0)
    del top_val_parts, top_idx_parts

    zero_mse_sum = 0.0
    post_mse_sum = 0.0
    touched = 0

    for eid in range(num_experts):
        mask = top_idx_cpu == eid
        if not mask.any():
            # Fallback unweighted quant for unvisited tail experts.
            if mode == "fp8":
                experts.gate_up_proj.data[eid] = quantize_fp8_e4m3_groupwise(
                    experts.gate_up_proj.data[eid], group_size=group_size
                )
                experts.down_proj.data[eid] = quantize_fp8_e4m3_groupwise(
                    experts.down_proj.data[eid], group_size=group_size
                )
            else:
                experts.gate_up_proj.data[eid] = quantize_asym_groupwise_awq(
                    experts.gate_up_proj.data[eid], bits=bits, group_size=group_size
                )
                experts.down_proj.data[eid] = quantize_asym_groupwise_awq(
                    experts.down_proj.data[eid], bits=bits, group_size=group_size
                )
            continue

        tok_idx, k_pos = torch.where(mask)
        if tok_idx.numel() > max_tokens_per_expert:
            pick = torch.linspace(0, tok_idx.numel() - 1, max_tokens_per_expert).long()
            tok_idx = tok_idx[pick]
            k_pos = k_pos[pick]

        rw = top_val_cpu[tok_idx, k_pos].clamp(min=1e-6).to(device=device, dtype=torch.float32)
        rw_sqrt = rw.pow(0.5 * float(router_weight_power)).unsqueeze(-1)
        x_e = x_all_cpu[tok_idx].to(device=device, dtype=torch.float32)

        # Teacher output for this expert.
        w_gu_orig = experts.gate_up_proj.data[eid].detach().to(device=device, dtype=torch.float32)
        w_dn_orig = experts.down_proj.data[eid].detach().to(device=device, dtype=torch.float32)
        gu_t = F.linear(x_e, w_gu_orig)
        g_t, u_t = gu_t.chunk(2, dim=-1)
        act_t = F.silu(g_t) * u_t
        y_t = F.linear(act_t, w_dn_orig) * rw.unsqueeze(-1)

        # Optional exact zero-cost SmoothSwiGLU migration before quantization.
        if use_smooth_swiglu:
            w_gu_work, w_dn_work = apply_smooth_swiglu_expert(w_gu_orig, w_dn_orig, act_t)
        else:
            w_gu_work, w_dn_work = w_gu_orig, w_dn_orig

        if mode == "fp8":
            w_gu_q = quantize_fp8_e4m3_groupwise(w_gu_work, group_size=group_size)
            w_dn_q = quantize_fp8_e4m3_groupwise(w_dn_work, group_size=group_size)
        elif mode == "awq":
            x_w = x_e * rw_sqrt
            h_in_diag = (x_w.pow(2).sum(dim=0)) / float(max(1, x_e.shape[0]))
            w_gu_q = quantize_asym_groupwise_awq(w_gu_work, bits=bits, group_size=group_size, h_diag=h_in_diag)
            if recompute_down_hessian or use_smooth_swiglu:
                gu_q = F.linear(x_e, w_gu_q)
                g_q, u_q = gu_q.chunk(2, dim=-1)
                act_q = F.silu(g_q) * u_q
            else:
                act_q = act_t
            act_w = act_q * rw_sqrt
            h_dn_diag = (act_w.pow(2).sum(dim=0)) / float(max(1, x_e.shape[0]))
            w_dn_q = quantize_asym_groupwise_awq(w_dn_work, bits=bits, group_size=group_size, h_diag=h_dn_diag)
        else:
            x_w = x_e * rw_sqrt
            h_in = (x_w.T @ x_w) / float(max(1, x_e.shape[0]))
            w_gu_q = apply_gptq_matrix(
                w_gu_work,
                h_in,
                bits=bits,
                group_size=group_size,
                damp_frac=damp_frac,
                actorder=use_actorder,
                use_awq_clip=True,
                use_fwht=use_fwht,
                apply_row_rescale=apply_row_rescale,
            )
            if recompute_down_hessian or use_smooth_swiglu:
                gu_q = F.linear(x_e, w_gu_q)
                g_q, u_q = gu_q.chunk(2, dim=-1)
                act_q = F.silu(g_q) * u_q
            else:
                act_q = act_t
            act_w = act_q * rw_sqrt
            h_dn = (act_w.T @ act_w) / float(max(1, x_e.shape[0]))
            w_dn_q = apply_gptq_matrix(
                w_dn_work,
                h_dn,
                bits=bits,
                group_size=group_size,
                damp_frac=damp_frac,
                actorder=use_actorder,
                use_awq_clip=True,
                use_fwht=use_fwht,
                apply_row_rescale=apply_row_rescale,
            )

        experts.gate_up_proj.data[eid] = w_gu_q.to(dtype)
        experts.down_proj.data[eid] = w_dn_q.to(dtype)

        gu_s = F.linear(x_e, w_gu_q)
        g_s, u_s = gu_s.chunk(2, dim=-1)
        y_s = F.linear(F.silu(g_s) * u_s, w_dn_q) * rw.unsqueeze(-1)
        zero_mse_sum += float(y_t.pow(2).mean().item())
        post_mse_sum += float((y_t - y_s).pow(2).mean().item())
        touched += 1

    rel_mse = post_mse_sum / max(zero_mse_sum, 1e-12)
    return {
        "experts_touched": float(touched),
        "zero_mse_mean": zero_mse_sum / max(1, touched),
        "post_mse_mean": post_mse_sum / max(1, touched),
        "relative_output_mse": rel_mse,
    }
