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


def _search_asym_clip_params_batched_io(
    w_grp_io: torch.Tensor,
    bits: int,
    h_diag_grp: Optional[torch.Tensor] = None,
    shrink_grid: Sequence[float] = (1.00, 0.94, 0.88, 0.82, 0.76),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Find activation-weighted asymmetric `(scale, zero)` for `[B, group_len, out_dim]` layout."""
    q_max = float((1 << bits) - 1)
    w_f = w_grp_io.float()
    col_min = w_f.amin(dim=1, keepdim=True)
    col_max = w_f.amax(dim=1, keepdim=True)
    mid = 0.5 * (col_min + col_max)
    half = 0.5 * (col_max - col_min).clamp(min=1e-8)

    if h_diag_grp is None:
        h_wt = torch.ones((w_f.shape[0], w_f.shape[1], 1), dtype=torch.float32, device=w_f.device)
    else:
        h_wt = torch.clamp(h_diag_grp.float(), min=1e-8).unsqueeze(-1)

    best_err = torch.full(
        (w_f.shape[0], 1, w_f.shape[2]), float("inf"), dtype=torch.float32, device=w_f.device
    )
    best_scale = ((2.0 * half) / q_max).clamp(min=1e-8)
    best_zero = torch.clamp(torch.round(-col_min / best_scale), 0.0, q_max)

    for shrink in shrink_grid:
        lo = mid - float(shrink) * half
        hi = mid + float(shrink) * half
        scale = ((hi - lo) / q_max).clamp(min=1e-8)
        zero = torch.clamp(torch.round(-lo / scale), 0.0, q_max)
        q_int = torch.clamp(torch.round(w_f / scale + zero), 0.0, q_max)
        w_rec = (q_int - zero) * scale
        err = ((w_f - w_rec).pow(2) * h_wt).sum(dim=1, keepdim=True)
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
    shrink_grid: Sequence[float] = (1.00, 0.94, 0.88, 0.82, 0.76),
) -> torch.Tensor:
    """Vectorized group-wise AWQ asymmetric clip search across ALL groups at once."""
    if bits >= 16:
        return weight.clone()
    orig_dtype = weight.dtype
    w_f = weight.detach().float()
    out_dim, in_dim = w_f.shape
    eff_gs = group_size if (group_size > 0 and in_dim % group_size == 0) else in_dim
    num_groups = in_dim // eff_gs
    q_max = float((1 << bits) - 1)

    # Reshape to [num_groups, eff_gs, out_dim] so every group runs in parallel.
    w_gio = w_f.view(out_dim, num_groups, eff_gs).permute(1, 2, 0).contiguous()
    h_gd = None
    if h_diag is not None:
        h_gd = h_diag.detach().float().to(w_f.device).view(num_groups, eff_gs)
    scale, zero = _search_asym_clip_params_batched_io(
        w_gio, bits=bits, h_diag_grp=h_gd, shrink_grid=shrink_grid
    )
    q_int = torch.clamp(torch.round(w_gio / scale + zero), 0.0, q_max)
    w_q = ((q_int - zero) * scale).permute(2, 0, 1).reshape(out_dim, in_dim).contiguous()
    if preserve_exact_zeros:
        w_q = torch.where(w_f == 0.0, torch.zeros_like(w_q), w_q)
    return w_q.to(orig_dtype)


def _pick_gptq_batch_size(device: torch.device, in_dim: int) -> int:
    """Choose a VRAM-safe batch of experts for contiguous `baddbmm_` GPTQ."""
    if device.type != "cuda":
        return 4
    free_gb = torch.cuda.mem_get_info(device)[0] / (1024 ** 3)
    if free_gb >= 24.0:
        return 16
    if free_gb >= 8.0:
        return 8
    return 4 if in_dim <= 2048 else 2


def apply_gptq_batched(
    weights: torch.Tensor,
    hessians: torch.Tensor,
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
    """Batched contiguous `[B, in_dim, out_dim]` `baddbmm_` Cholesky GPTQ (zero inner `.item()` syncs).

    Step 1: Optionally apply orthonormal FWHT to `weights` and `hessians`.
    Step 2: Build damped Cholesky `H_inv_upper` per expert (with optional `actorder` permutation).
    Step 3: Transpose to contiguous `[B, in_dim, out_dim]` and sweep `block_size` chunks with
            `baddbmm_` error propagation across all `B` experts in lockstep.
    Step 4: Un-permute, optionally invert FWHT, restore exact zeros, and optionally row-rescale.
    """
    if bits >= 16:
        return weights.clone()
    orig_dtype = weights.dtype
    device = weights.device
    batch_b, out_dim, in_dim = weights.shape

    w_orig = weights.detach().float()
    orig_zero_mask = (w_orig == 0.0) if preserve_exact_zeros else None

    did_fwht = False
    w_work = w_orig.clone()
    if use_fwht and in_dim > 1 and (in_dim & (in_dim - 1)) == 0:
        w_work = fwht_last_dim(w_work)
        did_fwht = True

    h_inv_u = torch.empty((batch_b, in_dim, in_dim), dtype=torch.float32, device=device)
    diag_perm_all = torch.empty((batch_b, in_dim), dtype=torch.float32, device=device)
    w_perm_all = torch.empty((batch_b, out_dim, in_dim), dtype=torch.float32, device=device)
    inv_perms: List[Optional[torch.Tensor]] = []
    eye_d = torch.eye(in_dim, dtype=torch.float32, device=device)
    idx_all = torch.arange(in_dim, device=device)
    awq_fallback: List[int] = []

    for b_idx in range(batch_b):
        h_mat = 0.5 * (hessians[b_idx].detach().float() + hessians[b_idx].detach().float().T).to(device)
        if did_fwht:
            h_tmp = fwht_last_dim(h_mat)
            h_mat = fwht_last_dim(h_tmp.T).T
            h_mat = 0.5 * (h_mat + h_mat.T)

        diag_h = torch.clamp(h_mat.diagonal(), min=0.0)
        dead = diag_h <= 1e-12
        h_mat[dead, dead] = 1.0
        w_row = w_work[b_idx].clone()
        w_row[:, dead] = 0.0

        if actorder:
            perm = torch.argsort(diag_h, descending=True)
            inv_perms.append(torch.argsort(perm))
            w_perm_all[b_idx] = w_row[:, perm]
            h_perm = h_mat[perm][:, perm]
            diag_perm_all[b_idx] = diag_h[perm]
        else:
            inv_perms.append(None)
            w_perm_all[b_idx] = w_row
            h_perm = h_mat
            diag_perm_all[b_idx] = diag_h

        mean_diag = max(float(h_perm.diagonal().mean().item()), 1e-8)
        solved = False
        for mult in (1.0, 10.0, 100.0):
            try:
                h_reg = h_perm.clone()
                h_reg[idx_all, idx_all] += max(float(damp_frac) * mult * mean_diag, 1e-8)
                chol = torch.linalg.cholesky(h_reg)
                h_inv_lower = torch.cholesky_inverse(chol)
                h_inv_u[b_idx] = torch.linalg.cholesky(h_inv_lower, upper=True)
                solved = True
                break
            except RuntimeError:
                continue
        if not solved:
            awq_fallback.append(b_idx)
            h_inv_u[b_idx] = eye_d

    q_max = float((1 << bits) - 1)
    eff_gs = group_size if (group_size > 0 and in_dim % group_size == 0) else in_dim
    shrink_grid = (1.00, 0.94, 0.88, 0.82, 0.76) if use_awq_clip else (1.00,)

    # Contiguous [B, in_dim, out_dim] layout eliminates non-contiguous column strides and CPU syncs.
    w_t = w_perm_all.transpose(1, 2).contiguous()
    del w_perm_all
    q_t = torch.zeros_like(w_t)

    cur_scale: Optional[torch.Tensor] = None
    cur_zero: Optional[torch.Tensor] = None
    cur_grp_id = -1

    for blk_start in range(0, in_dim, block_size):
        blk_end = min(blk_start + block_size, in_dim)
        count = blk_end - blk_start
        w_blk = w_t[:, blk_start:blk_end, :].clone()
        q_blk = torch.zeros_like(w_blk)
        err_blk = torch.zeros_like(w_blk)
        h_inv_blk = h_inv_u[:, blk_start:blk_end, blk_start:blk_end]
        # Precompute reciprocal diagonal outside the column loop (zero `.item()` syncs!).
        h_diag_inv = 1.0 / torch.clamp(h_inv_blk.diagonal(dim1=1, dim2=2), min=1e-8)

        for local_j in range(count):
            col_j = blk_start + local_j
            grp_id = col_j // eff_gs
            if grp_id != cur_grp_id:
                cur_grp_id = grp_id
                g_end = min((grp_id + 1) * eff_gs, in_dim)
                slice_end = min(g_end - blk_start, count)
                w_grp_slice = w_blk[:, local_j:slice_end, :]
                if blk_start + slice_end < g_end:
                    w_grp_full = torch.cat([w_grp_slice, w_t[:, blk_end:g_end, :]], dim=1)
                else:
                    w_grp_full = w_grp_slice
                cur_scale, cur_zero = _search_asym_clip_params_batched_io(
                    w_grp_full,
                    bits=bits,
                    h_diag_grp=diag_perm_all[:, col_j:g_end],
                    shrink_grid=shrink_grid,
                )

            w_col = w_blk[:, local_j : local_j + 1, :]
            q_int = torch.clamp(torch.round(w_col / cur_scale + cur_zero), 0.0, q_max)
            q_col = (q_int - cur_zero) * cur_scale
            q_blk[:, local_j : local_j + 1, :] = q_col

            err_col = (w_col - q_col) * h_diag_inv[:, local_j : local_j + 1].unsqueeze(-1)
            err_blk[:, local_j : local_j + 1, :] = err_col
            if local_j + 1 < count:
                w_blk[:, local_j + 1 :, :].baddbmm_(
                    h_inv_blk[:, local_j : local_j + 1, local_j + 1 :].transpose(1, 2),
                    err_col,
                    alpha=-1.0,
                )

        q_t[:, blk_start:blk_end, :] = q_blk
        if blk_end < in_dim:
            w_t[:, blk_end:, :].baddbmm_(
                h_inv_u[:, blk_start:blk_end, blk_end:].transpose(1, 2),
                err_blk,
                alpha=-1.0,
            )

    q_perm_out = q_t.transpose(1, 2).contiguous()
    del w_t, q_t, h_inv_u

    q_final = torch.empty_like(q_perm_out)
    for b_idx in range(batch_b):
        inv_p = inv_perms[b_idx]
        q_row = q_perm_out[b_idx] if inv_p is None else q_perm_out[b_idx, :, inv_p]
        if b_idx in awq_fallback:
            h_raw = hessians[b_idx].detach().float().to(device)
            if did_fwht:
                h_tmp = fwht_last_dim(h_raw)
                h_raw = fwht_last_dim(h_tmp.T).T
            q_row = quantize_asym_groupwise_awq(
                w_work[b_idx],
                bits=bits,
                group_size=eff_gs,
                h_diag=torch.clamp(h_raw.diagonal(), min=0.0),
                preserve_exact_zeros=False,
                shrink_grid=shrink_grid,
            ).float()
        q_final[b_idx] = q_row

    if did_fwht:
        q_final = fwht_last_dim(q_final)

    if orig_zero_mask is not None and not did_fwht:
        q_final = torch.where(orig_zero_mask, torch.zeros_like(q_final), q_final)

    if apply_row_rescale:
        for b_idx in range(batch_b):
            h_sym = 0.5 * (hessians[b_idx].detach().float() + hessians[b_idx].detach().float().T).to(device)
            q_final[b_idx] = apply_row_energy_rescale(
                q_final[b_idx],
                w_orig[b_idx],
                h_sym,
                ridge_frac=max(damp_frac, 0.01),
                s_min=0.80,
                s_max=1.30,
            )

    return q_final.to(orig_dtype)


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
    """Single-matrix Cholesky GPTQ delegating to `apply_gptq_batched` for exact parity."""
    return apply_gptq_batched(
        weight.unsqueeze(0),
        hessian.unsqueeze(0),
        bits=bits,
        group_size=group_size,
        damp_frac=damp_frac,
        block_size=block_size,
        actorder=actorder,
        use_awq_clip=use_awq_clip,
        use_fwht=use_fwht,
        apply_row_rescale=apply_row_rescale,
        preserve_exact_zeros=preserve_exact_zeros,
    ).squeeze(0)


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

    active_eids: List[int] = []
    for eid in range(num_experts):
        mask = top_idx_cpu == eid
        if not mask.any():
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
        else:
            active_eids.append(eid)

    if mode != "gptq_awq":
        batch_step = 1
    else:
        batch_step = _pick_gptq_batch_size(device, gate_w.shape[1])

    for b_start in range(0, len(active_eids), batch_step):
        batch_eids = active_eids[b_start : b_start + batch_step]
        w_gu_list: List[torch.Tensor] = []
        h_in_list: List[torch.Tensor] = []
        w_dn_list: List[torch.Tensor] = []
        x_e_list: List[torch.Tensor] = []
        rw_list: List[torch.Tensor] = []
        rw_sqrt_list: List[torch.Tensor] = []
        act_t_list: List[torch.Tensor] = []
        y_t_list: List[torch.Tensor] = []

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
            if mode == "gptq_awq":
                h_in_list.append((x_w.T @ x_w) / float(max(1, x_e.shape[0])))
            else:
                h_in_list.append((x_w.pow(2).sum(dim=0)) / float(max(1, x_e.shape[0])))

            w_gu_list.append(w_gu_work)
            w_dn_list.append(w_dn_work)
            x_e_list.append(x_e)
            rw_list.append(rw)
            rw_sqrt_list.append(rw_sqrt)
            act_t_list.append(act_t)
            y_t_list.append(y_t)

        if mode == "fp8":
            w_gu_q_list = [quantize_fp8_e4m3_groupwise(w, group_size=group_size) for w in w_gu_list]
        elif mode == "awq":
            w_gu_q_list = [
                quantize_asym_groupwise_awq(w, bits=bits, group_size=group_size, h_diag=hd)
                for w, hd in zip(w_gu_list, h_in_list)
            ]
        else:
            gu_q_batch = apply_gptq_batched(
                torch.stack(w_gu_list, dim=0),
                torch.stack(h_in_list, dim=0),
                bits=bits,
                group_size=group_size,
                damp_frac=damp_frac,
                actorder=use_actorder,
                use_awq_clip=True,
                use_fwht=use_fwht,
                apply_row_rescale=apply_row_rescale,
            )
            w_gu_q_list = [gu_q_batch[idx] for idx in range(len(batch_eids))]
            del gu_q_batch
        del h_in_list

        h_dn_list: List[torch.Tensor] = []
        for idx in range(len(batch_eids)):
            if recompute_down_hessian or use_smooth_swiglu:
                gu_q = F.linear(x_e_list[idx], w_gu_q_list[idx])
                g_q, u_q = gu_q.chunk(2, dim=-1)
                act_q = F.silu(g_q) * u_q
            else:
                act_q = act_t_list[idx]
            act_w = act_q * rw_sqrt_list[idx]
            if mode == "gptq_awq":
                h_dn_list.append((act_w.T @ act_w) / float(max(1, x_e_list[idx].shape[0])))
            else:
                h_dn_list.append((act_w.pow(2).sum(dim=0)) / float(max(1, x_e_list[idx].shape[0])))

        if mode == "fp8":
            w_dn_q_list = [quantize_fp8_e4m3_groupwise(w, group_size=group_size) for w in w_dn_list]
        elif mode == "awq":
            w_dn_q_list = [
                quantize_asym_groupwise_awq(w, bits=bits, group_size=group_size, h_diag=hd)
                for w, hd in zip(w_dn_list, h_dn_list)
            ]
        else:
            dn_q_batch = apply_gptq_batched(
                torch.stack(w_dn_list, dim=0),
                torch.stack(h_dn_list, dim=0),
                bits=bits,
                group_size=group_size,
                damp_frac=damp_frac,
                actorder=use_actorder,
                use_awq_clip=True,
                use_fwht=use_fwht,
                apply_row_rescale=apply_row_rescale,
            )
            w_dn_q_list = [dn_q_batch[idx] for idx in range(len(batch_eids))]
            del dn_q_batch
        del h_dn_list

        for idx, eid in enumerate(batch_eids):
            w_gu_q = w_gu_q_list[idx]
            w_dn_q = w_dn_q_list[idx]
            experts.gate_up_proj.data[eid] = w_gu_q.to(dtype)
            experts.down_proj.data[eid] = w_dn_q.to(dtype)

            gu_s = F.linear(x_e_list[idx], w_gu_q)
            g_s, u_s = gu_s.chunk(2, dim=-1)
            y_s = F.linear(F.silu(g_s) * u_s, w_dn_q) * rw_list[idx].unsqueeze(-1)
            zero_mse_sum += float(y_t_list[idx].pow(2).mean().item())
            post_mse_sum += float((y_t_list[idx] - y_s).pow(2).mean().item())
            touched += 1

    rel_mse = post_mse_sum / max(zero_mse_sum, 1e-12)
    return {
        "experts_touched": float(touched),
        "zero_mse_mean": zero_mse_sum / max(1, touched),
        "post_mse_mean": post_mse_sum / max(1, touched),
        "relative_output_mse": rel_mse,
    }
