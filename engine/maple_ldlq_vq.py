"""MAPLE-LDLQ-VQ: Randomized Hadamard + Antipodal Gaussian Vector Quantization + Block-LDLQ.

Compresses `transformers 5.24.1` fused 3D MoE tensors (`gate_up_proj`, `down_proj`) into
sub-3.3-bit and sub-2-bit regimes with zero zero-point overhead:
  - `nf2` (`1D`, 4 levels, group-64 FP16 scale): exact `2.2500 bpw` (vs `2.2813` asym INT2)
  - `nf3` (`1D`, 8 levels, group-64 FP16 scale): exact `3.2500 bpw` (vs `3.2969` asym INT3)
  - `vq4d_256` (`4D`, 256 antipodal centroids, 1 uint8/4 weights): exact `2.2500 bpw`
  - `vq4d_64` (`4D`, 64 antipodal centroids, 6 bits/4 weights): exact `1.7500 bpw`
  - `vq2d_64` (`2D`, 64 antipodal centroids, 6 bits/2 weights): exact `3.2500 bpw`

Every codebook is globally shared (~0.5-4 KB total across the entire model, amortized < 0.0001 bpw)
and strictly antipodal (`c` paired with `-c`) so its mean is identically zero and drift across
16-48 layers stays bounded. Randomized Hadamard Transform (`RHT`: deterministic +/-1 signs +
orthonormal FWHT) flattens outlier channels into near-isotropic Gaussian coordinates with zero
storage bytes beyond a single integer seed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from maple_gptq_awq import (
    _pick_gptq_batch_size,
    apply_smooth_swiglu_expert,
    fwht_last_dim,
)


@dataclass(frozen=True)
class VqSchemeSpec:
    """Exact geometry and byte-honest storage spec for one vector/scalar codebook."""

    name: str
    vec_dim: int
    num_centroids: int
    bits_per_centroid: int
    group_size: int = 64

    def exact_bpw(self, total_params: int = 0) -> float:
        """Exact bits per original weight including payload, FP16 scale, and optional codebook."""
        payload_bpw = float(self.bits_per_centroid) / float(self.vec_dim)
        scale_bpw = 16.0 / float(max(1, self.group_size))
        codebook_bpw = 0.0
        if total_params > 0:
            codebook_bits = float(self.num_centroids * self.vec_dim * 16)
            codebook_bpw = codebook_bits / float(total_params)
        return round(payload_bpw + scale_bpw + codebook_bpw, 4)


VQ_SCHEMES: Dict[str, VqSchemeSpec] = {
    "nf2": VqSchemeSpec("nf2", vec_dim=1, num_centroids=4, bits_per_centroid=2, group_size=64),
    "nf3": VqSchemeSpec("nf3", vec_dim=1, num_centroids=8, bits_per_centroid=3, group_size=64),
    "vq4d_64": VqSchemeSpec("vq4d_64", vec_dim=4, num_centroids=64, bits_per_centroid=6, group_size=64),
    "vq4d_256": VqSchemeSpec("vq4d_256", vec_dim=4, num_centroids=256, bits_per_centroid=8, group_size=64),
    "vq2d_64": VqSchemeSpec("vq2d_64", vec_dim=2, num_centroids=64, bits_per_centroid=6, group_size=64),
}

_CODEBOOK_CACHE: Dict[Tuple[str, str], torch.Tensor] = {}
_SIGN_CACHE: Dict[Tuple[int, int, str], torch.Tensor] = {}


def get_rademacher_signs(dim: int, seed: int, device: torch.device) -> torch.Tensor:
    """Return cached deterministic `+/-1` float32 sign vector of shape `[dim]` for RHT."""
    key = (int(dim), int(seed), str(device))
    cached = _SIGN_CACHE.get(key)
    if cached is not None:
        return cached
    # Step 1: Generate reproducible signs on CPU so Windows, Linux, and Colab match identically.
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    bits = torch.randint(0, 2, (int(dim),), generator=gen, dtype=torch.int64)
    signs = (bits.float() * 2.0 - 1.0).to(device=device, dtype=torch.float32)
    _SIGN_CACHE[key] = signs
    return signs


def apply_rht_last_dim(tensor: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Apply forward Randomized Hadamard Transform `FWHT(x * signs)` along the last dimension."""
    return fwht_last_dim(tensor.float() * signs.view(*([1] * (tensor.ndim - 1)), -1))


def invert_rht_last_dim(tensor: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Apply exact inverse Randomized Hadamard Transform `FWHT(x) * signs` along the last dimension."""
    return fwht_last_dim(tensor.float()) * signs.view(*([1] * (tensor.ndim - 1)), -1)


def _fit_antipodal_gaussian_codebook(vec_dim: int, num_centroids: int, seed: int = 2026) -> torch.Tensor:
    """Fit a zero-mean antipodal (`c` and `-c`) Lloyd-Max Gaussian codebook `[K, vec_dim]` on CPU."""
    if num_centroids % 2 != 0:
        raise ValueError(f"Antipodal codebook requires even centroid count, got {num_centroids}")
    half_count = num_centroids // 2
    # Step 1: Draw large balanced antipodal training cloud in N(0, I_d) with fixed seed.
    gen = torch.Generator(device="cpu").manual_seed(seed + vec_dim * 31 + num_centroids)
    sample_count = 65536 if num_centroids >= 256 else 32768
    samples = torch.randn(sample_count, vec_dim, generator=gen, dtype=torch.float32)

    # Step 2: Initialize half centroids via farthest-pair-free random Gaussian draws, mirrored by -c.
    pos_init = samples[:half_count].clone()
    centroids = torch.cat([pos_init, -pos_init], dim=0)
    num_iters = 22 if num_centroids >= 256 else 28

    for _ in range(num_iters):
        # Exact formula: ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x.c (fast matmul argmin).
        c_norm_sq = centroids.pow(2).sum(dim=-1)
        scores = 2.0 * (samples @ centroids.T) - c_norm_sq.unsqueeze(0)
        assign = scores.argmax(dim=-1)

        sums = torch.zeros((num_centroids, vec_dim), dtype=torch.float32)
        counts = torch.zeros((num_centroids, 1), dtype=torch.float32)
        sums.index_add_(0, assign, samples)
        counts.index_add_(0, assign, torch.ones((sample_count, 1), dtype=torch.float32))

        # Step 3: Enforce exact antipodal symmetry by pooling cluster k with its mirror (k + half).
        pos_sums = sums[:half_count] - sums[half_count:]
        pos_counts = counts[:half_count] + counts[half_count:]
        empty_mask = pos_counts.squeeze(-1) <= 0.0
        pos_updated = pos_sums / pos_counts.clamp(min=1.0)
        if empty_mask.any():
            num_empty = int(empty_mask.sum().item())
            rand_idx = torch.randint(0, sample_count, (num_empty,), generator=gen)
            pos_updated[empty_mask] = samples[rand_idx]
        centroids = torch.cat([pos_updated, -pos_updated], dim=0)

    # Step 4: Return empirical Lloyd-Max centroids (variance shrink ~0.94..1.0 naturally matches N(0, 1)).
    return centroids.contiguous()


def get_vq_codebook(scheme_name: str, device: torch.device) -> torch.Tensor:
    """Return cached universal antipodal Gaussian codebook `[K, vec_dim]` on `device`."""
    if scheme_name not in VQ_SCHEMES:
        raise ValueError(f"Unknown VQ scheme '{scheme_name}'. Valid: {sorted(VQ_SCHEMES)}")
    key = (scheme_name, str(device))
    cached = _CODEBOOK_CACHE.get(key)
    if cached is not None:
        return cached

    spec = VQ_SCHEMES[scheme_name]
    cpu_key = (scheme_name, "cpu")
    cpu_cb = _CODEBOOK_CACHE.get(cpu_key)
    if cpu_cb is None:
        if scheme_name == "nf2":
            cpu_cb = torch.tensor([[-1.5104], [-0.4528], [0.4528], [1.5104]], dtype=torch.float32)
        elif scheme_name == "nf3":
            cpu_cb = torch.tensor(
                [[-2.1519], [-1.3440], [-0.7560], [-0.2451], [0.2451], [0.7560], [1.3440], [2.1519]],
                dtype=torch.float32,
            )
        else:
            cpu_cb = _fit_antipodal_gaussian_codebook(spec.vec_dim, spec.num_centroids)
        _CODEBOOK_CACHE[cpu_key] = cpu_cb

    dev_cb = cpu_cb.to(device=device, dtype=torch.float32).contiguous()
    _CODEBOOK_CACHE[key] = dev_cb
    return dev_cb


def quantize_vq_tuple_batch(
    w_tuples: torch.Tensor,
    codebook: torch.Tensor,
    scales: torch.Tensor,
    h_diag_tuple: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Find Hessian-weighted nearest codebook vector for `[..., vec_dim]` weights and scales.

    Parameters
    ----------
    w_tuples: `[batch_b, out_dim, vec_dim]` float32 weight tuples.
    codebook: `[num_k, vec_dim]` float32 universal centroids.
    scales:   `[batch_b, out_dim, 1]` positive FP16/FP32 group RMS scales.
    h_diag_tuple: optional `[batch_b, vec_dim]` positive Hessian diagonal weights.
    """
    batch_b, out_dim, vec_dim = w_tuples.shape
    num_k = codebook.shape[0]
    safe_scales = scales.clamp(min=1e-8)
    w_norm = w_tuples / safe_scales

    if h_diag_tuple is None:
        # Exact formula: min_c ||w_n - c||^2 <=> max_c (2 w_n.c - ||c||^2).
        c_norm_sq = codebook.pow(2).sum(dim=-1)
        flat_wn = w_norm.reshape(-1, vec_dim)
        scores = 2.0 * (flat_wn @ codebook.T) - c_norm_sq.unsqueeze(0)
        best_idx = scores.argmax(dim=-1).view(batch_b, out_dim)
    else:
        # Exact formula: min_c sum_d h_d (w_{n,d} - c_d)^2 <=> max_c (2 (h*w_n).c - h.(c^2)).
        h_pos = h_diag_tuple.clamp(min=1e-10)
        hw = (w_norm * h_pos.unsqueeze(1))
        cross = torch.matmul(hw, codebook.T)
        cb_sq = codebook.pow(2)
        penalty = torch.matmul(h_pos, cb_sq.T).unsqueeze(1)
        best_idx = (2.0 * cross - penalty).argmax(dim=-1)

    chosen = codebook[best_idx.reshape(-1)].view(batch_b, out_dim, vec_dim)
    dequant = chosen * safe_scales
    return best_idx, dequant


def fit_group_vq_scales(
    w_grp_io: torch.Tensor,
    codebook: torch.Tensor,
    h_diag_grp: Optional[torch.Tensor] = None,
    num_iters: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fit optimal per-row, per-group positive scale `[B, 1, out_dim]` for one `[B, group_size, out_dim]` group.

    Step 1: Initialize scale with Hessian-weighted RMS sigma per row.
    Step 2: Alternate nearest-centroid assignment and closed-form scale update:
            `scale = sum(h * w * c) / max(sum(h * c^2), 1e-12)`.
    """
    batch_b, grp_len, out_dim = w_grp_io.shape
    vec_dim = int(codebook.shape[1])
    if grp_len % vec_dim != 0:
        raise ValueError(f"group_size {grp_len} must be divisible by vec_dim {vec_dim}")
    num_vecs = grp_len // vec_dim

    if h_diag_grp is None:
        h_vec = torch.ones((batch_b, num_vecs, vec_dim), dtype=torch.float32, device=w_grp_io.device)
        w_sq_mean = w_grp_io.pow(2).mean(dim=1, keepdim=True)
    else:
        h_pos = torch.clamp(h_diag_grp.float(), min=1e-10)
        h_vec = h_pos.view(batch_b, num_vecs, vec_dim)
        h_wt = h_pos.unsqueeze(-1)
        w_sq_mean = (w_grp_io.pow(2) * h_wt).sum(dim=1, keepdim=True) / h_wt.sum(dim=1, keepdim=True).clamp(min=1e-10)

    # Reshape to [B, num_vecs, out_dim, vec_dim] -> pack into [B * num_vecs, out_dim, vec_dim].
    w_tuples = w_grp_io.view(batch_b, num_vecs, vec_dim, out_dim).permute(0, 1, 3, 2).contiguous()
    h_tuples = h_vec.unsqueeze(2)
    scale = torch.sqrt(w_sq_mean.clamp(min=1e-12)).squeeze(1)  # [B, out_dim]

    c_norm_sq = codebook.pow(2)
    for _ in range(max(1, num_iters)):
        safe_s = scale.clamp(min=1e-8)
        w_norm = w_tuples / safe_s.view(batch_b, 1, out_dim, 1)
        hw = w_norm * h_tuples
        cross = torch.matmul(hw.reshape(-1, out_dim, vec_dim), codebook.T)
        penalty = torch.matmul(h_vec.reshape(-1, vec_dim), c_norm_sq.T).unsqueeze(1)
        best_idx = (2.0 * cross - penalty).argmax(dim=-1).view(batch_b, num_vecs, out_dim)
        chosen = codebook[best_idx.reshape(-1)].view(batch_b, num_vecs, out_dim, vec_dim)
        num = (h_tuples * w_tuples * chosen).sum(dim=(1, 3))
        den = (h_tuples * chosen.pow(2)).sum(dim=(1, 3)).clamp(min=1e-12)
        new_scale = (num / den).clamp(min=1e-8)
        # Keep scale numerically well-behaved on near-zero dead rows.
        scale = torch.where(den > 1e-10, new_scale, safe_s)

    # Simulate exact FP16 stored group scale so fake-quant error matches packed checkpoints.
    scale_fp16 = scale.to(torch.float16).float().clamp(min=1e-8)
    return scale_fp16.unsqueeze(1), best_idx


def apply_ldlq_vq_batched(
    weights: torch.Tensor,
    hessians: torch.Tensor,
    scheme_name: str = "vq4d_256",
    group_size: int = 64,
    damp_frac: float = 0.01,
    block_size: int = 128,
    use_rht: bool = True,
    rht_seed: int = 1337,
    scale_iters: int = 2,
    preserve_exact_zeros: bool = False,
) -> torch.Tensor:
    """Quantize `[B, out_dim, in_dim]` weights with `RHT + Block-LDLQ + Antipodal VQ`."""
    if scheme_name not in VQ_SCHEMES:
        raise ValueError(f"Unknown VQ scheme '{scheme_name}'")
    spec = VQ_SCHEMES[scheme_name]
    vec_dim = int(spec.vec_dim)
    orig_dtype = weights.dtype
    device = weights.device
    batch_b, out_dim, in_dim = weights.shape
    if in_dim % vec_dim != 0:
        raise ValueError(f"in_dim={in_dim} must be divisible by vec_dim={vec_dim}")
    eff_gs = group_size if (group_size > 0 and in_dim % group_size == 0 and group_size % vec_dim == 0) else in_dim
    codebook = get_vq_codebook(scheme_name, device=device)

    w_orig = weights.detach().float()
    orig_zero_mask = (w_orig == 0.0) if preserve_exact_zeros else None

    # Step 1: Optional Randomized Hadamard Transform (zero extra bytes via fixed seed).
    did_rht = False
    signs: Optional[torch.Tensor] = None
    w_work = w_orig.clone()
    if use_rht and in_dim > 1 and (in_dim & (in_dim - 1)) == 0:
        signs = get_rademacher_signs(in_dim, seed=rht_seed, device=device)
        w_work = apply_rht_last_dim(w_work, signs)
        did_rht = True

    # Step 2: Build upper Cholesky factor U of H^{-1} = U^T U for each expert in the batch.
    # Exact identity: for block J of size vec_dim, E_J = (W_J - Q_J) @ U_{J,J}^{-1} and W_K -= E_J @ U_{J,K}.
    h_inv_u = torch.empty((batch_b, in_dim, in_dim), dtype=torch.float32, device=device)
    diag_h_all = torch.empty((batch_b, in_dim), dtype=torch.float32, device=device)
    idx_all = torch.arange(in_dim, device=device)
    eye_d = torch.eye(in_dim, dtype=torch.float32, device=device)

    for b_idx in range(batch_b):
        h_mat = 0.5 * (hessians[b_idx].detach().float() + hessians[b_idx].detach().float().T).to(device)
        if did_rht and signs is not None:
            # Rotate H -> FWHT(D H D) FWHT so rotated weight & Hessian match identically.
            h_mat = h_mat * signs.unsqueeze(0) * signs.unsqueeze(1)
            h_tmp = fwht_last_dim(h_mat)
            h_mat = fwht_last_dim(h_tmp.T).T
            h_mat = 0.5 * (h_mat + h_mat.T)

        diag_h = torch.clamp(h_mat.diagonal(), min=0.0)
        dead = diag_h <= 1e-12
        h_mat[dead, dead] = 1.0
        w_work[b_idx, :, dead] = 0.0
        diag_h_all[b_idx] = torch.where(dead, torch.full_like(diag_h, 1e-10), diag_h)

        mean_diag = max(float(h_mat.diagonal().mean().item()), 1e-8)
        solved = False
        for mult in (1.0, 10.0, 100.0):
            try:
                h_reg = h_mat.clone()
                h_reg[idx_all, idx_all] += max(float(damp_frac) * mult * mean_diag, 1e-8)
                chol = torch.linalg.cholesky(h_reg)
                h_inv_lower = torch.cholesky_inverse(chol)
                h_inv_u[b_idx] = torch.linalg.cholesky(h_inv_lower, upper=True)
                solved = True
                break
            except RuntimeError:
                continue
        if not solved:
            h_inv_u[b_idx] = eye_d

    # Step 3: Sweep in block_size macro-blocks using contiguous [B, in_dim, out_dim] layout.
    eff_bs = max(vec_dim, (block_size // vec_dim) * vec_dim)
    w_t = w_work.transpose(1, 2).contiguous()
    del w_work
    q_t = torch.zeros_like(w_t)
    cur_scale: Optional[torch.Tensor] = None
    cur_grp_id = -1

    for blk_start in range(0, in_dim, eff_bs):
        blk_end = min(blk_start + eff_bs, in_dim)
        blk_len = blk_end - blk_start
        w_blk = w_t[:, blk_start:blk_end, :].clone()
        q_blk = torch.zeros_like(w_blk)
        err_blk = torch.zeros_like(w_blk)
        u_blk = h_inv_u[:, blk_start:blk_end, blk_start:blk_end]

        for off in range(0, blk_len, vec_dim):
            col = blk_start + off
            grp_id = col // eff_gs
            if grp_id != cur_grp_id:
                g_start = grp_id * eff_gs
                g_end = min(g_start + eff_gs, in_dim)
                if g_start >= blk_start and g_end <= blk_end:
                    w_grp = w_blk[:, g_start - blk_start : g_end - blk_start, :]
                else:
                    w_grp = w_t[:, g_start:g_end, :]
                cur_scale, _ = fit_group_vq_scales(
                    w_grp, codebook=codebook, h_diag_grp=diag_h_all[:, g_start:g_end], num_iters=scale_iters
                )
                cur_grp_id = grp_id

            assert cur_scale is not None
            # Tuple shape: [B, out_dim, vec_dim].
            w_tup = w_blk[:, off : off + vec_dim, :].transpose(1, 2).contiguous()
            h_tup = diag_h_all[:, col : col + vec_dim]
            _, q_tup = quantize_vq_tuple_batch(
                w_tup,
                codebook=codebook,
                scales=cur_scale.transpose(1, 2).contiguous(),
                h_diag_tuple=h_tup,
            )
            q_col = q_tup.transpose(1, 2).contiguous()
            q_blk[:, off : off + vec_dim, :] = q_col

            diff_col = w_blk[:, off : off + vec_dim, :] - q_col
            if vec_dim == 1:
                u_diag = u_blk[:, off : off + 1, off : off + 1].clamp(min=1e-8)
                err_col = diff_col / u_diag
            else:
                u_diag = u_blk[:, off : off + vec_dim, off : off + vec_dim]
                # Exact formula: H_inv = U^T U => U_JJ^T * E_J = (W_J - Q_J), then W_K -= U_JK^T * E_J.
                # Lower-triangular solve with U_JJ^T matches exact Schur complement H_KK^{-1} H_KJ (W_J - Q_J).
                err_col = torch.linalg.solve_triangular(u_diag.transpose(1, 2), diff_col, upper=False)
            err_blk[:, off : off + vec_dim, :] = err_col

            if off + vec_dim < blk_len:
                u_row = u_blk[:, off : off + vec_dim, off + vec_dim :]
                w_blk[:, off + vec_dim :, :].baddbmm_(u_row.transpose(1, 2), err_col, beta=1.0, alpha=-1.0)

        q_t[:, blk_start:blk_end, :] = q_blk
        if blk_end < in_dim:
            u_rem = h_inv_u[:, blk_start:blk_end, blk_end:]
            w_t[:, blk_end:, :].baddbmm_(u_rem.transpose(1, 2), err_blk, beta=1.0, alpha=-1.0)

    # Step 4: Transpose back, invert RHT, and restore optional exact zeros.
    w_out = q_t.transpose(1, 2).contiguous()
    if did_rht and signs is not None:
        w_out = invert_rht_last_dim(w_out, signs)
    if orig_zero_mask is not None:
        w_out = torch.where(orig_zero_mask, torch.zeros_like(w_out), w_out)
    return w_out.to(orig_dtype)


def apply_maple_ldlq_vq_layer(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    num_experts: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
    scheme_name: str = "vq4d_256",
    group_size: int = 64,
    router_weight_power: float = 2.0,
    damp_frac: float = 0.01,
    use_rht: bool = True,
    rht_seed: int = 1337,
    use_smooth_swiglu: bool = True,
    recompute_down_hessian: bool = True,
    max_tokens_per_expert: int = 2048,
    scale_iters: int = 2,
) -> Dict[str, float]:
    """Compress one `transformers 5.24.1` fused 3D MoE layer using `SmoothSwiGLU + RHT + LDLQ-VQ`."""
    mlp = layer.mlp
    experts = mlp.experts
    gate_w = mlp.gate.weight.detach().to(device=device, dtype=torch.float32)

    # Stream activations from CPU RAM to stay well under T4 15 GiB VRAM ceiling.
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

    active_eids: List[int] = []
    total_params = 0
    zero_mse_sum = 0.0
    post_mse_sum = 0.0
    touched = 0

    for eid in range(num_experts):
        mask = top_idx_cpu == eid
        w_gu_orig = experts.gate_up_proj.data[eid].detach().to(device=device, dtype=torch.float32)
        w_dn_orig = experts.down_proj.data[eid].detach().to(device=device, dtype=torch.float32)
        total_params += int(w_gu_orig.numel() + w_dn_orig.numel())
        if not mask.any():
            # Quantize unrouted tail experts cleanly with identity Hessian.
            h_id_gu = torch.eye(w_gu_orig.shape[1], dtype=torch.float32, device=device)
            h_id_dn = torch.eye(w_dn_orig.shape[1], dtype=torch.float32, device=device)
            experts.gate_up_proj.data[eid] = apply_ldlq_vq_batched(
                w_gu_orig.unsqueeze(0), h_id_gu.unsqueeze(0),
                scheme_name=scheme_name, group_size=group_size, use_rht=use_rht,
                rht_seed=rht_seed, scale_iters=scale_iters,
            )[0].to(dtype)
            experts.down_proj.data[eid] = apply_ldlq_vq_batched(
                w_dn_orig.unsqueeze(0), h_id_dn.unsqueeze(0),
                scheme_name=scheme_name, group_size=group_size, use_rht=use_rht,
                rht_seed=rht_seed + 17, scale_iters=scale_iters,
            )[0].to(dtype)
        else:
            active_eids.append(eid)
    batch_step = _pick_gptq_batch_size(device, gate_w.shape[1])
    for b_start in range(0, len(active_eids), batch_step):
        batch_eids = active_eids[b_start : b_start + batch_step]
        gu_work_list, dn_work_list, h_in_list = [], [], []
        x_e_list, rw_list, rw_sqrt_list, act_t_list, y_t_list = [], [], [], [], []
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
            gu_work_list.append(w_gu_work)
            dn_work_list.append(w_dn_work)
            h_in_list.append(0.5 * (h_in + h_in.T))
            x_e_list.append(x_e)
            rw_list.append(rw)
            rw_sqrt_list.append(rw_sqrt)
            act_t_list.append(act_t)
            y_t_list.append(y_t)

        gu_q_batch = apply_ldlq_vq_batched(
            torch.stack(gu_work_list, dim=0),
            torch.stack(h_in_list, dim=0),
            scheme_name=scheme_name,
            group_size=group_size,
            damp_frac=damp_frac,
            use_rht=use_rht,
            rht_seed=rht_seed,
            scale_iters=scale_iters,
        ).float()
        del gu_work_list, h_in_list

        h_dn_list = []
        for idx in range(len(batch_eids)):
            w_gu_q = gu_q_batch[idx]
            if recompute_down_hessian or use_smooth_swiglu:
                gu_q = F.linear(x_e_list[idx], w_gu_q)
                g_q, u_q = gu_q.chunk(2, dim=-1)
                act_q = F.silu(g_q) * u_q
            else:
                act_q = act_t_list[idx]
            act_w = act_q * rw_sqrt_list[idx]
            h_dn = (act_w.T @ act_w) / float(max(1, x_e_list[idx].shape[0]))
            h_dn_list.append(0.5 * (h_dn + h_dn.T))

        dn_q_batch = apply_ldlq_vq_batched(
            torch.stack(dn_work_list, dim=0),
            torch.stack(h_dn_list, dim=0),
            scheme_name=scheme_name,
            group_size=group_size,
            damp_frac=damp_frac,
            use_rht=use_rht,
            rht_seed=rht_seed + 17,
            scale_iters=scale_iters,
        ).float()
        del dn_work_list, h_dn_list

        for idx, eid in enumerate(batch_eids):
            w_gu_q = gu_q_batch[idx]
            w_dn_q = dn_q_batch[idx]
            experts.gate_up_proj.data[eid] = w_gu_q.to(dtype)
            experts.down_proj.data[eid] = w_dn_q.to(dtype)

            gu_s = F.linear(x_e_list[idx], w_gu_q)
            g_s, u_s = gu_s.chunk(2, dim=-1)
            y_s = F.linear(F.silu(g_s) * u_s, w_dn_q) * rw_list[idx].unsqueeze(-1)
            zero_mse_sum += float(y_t_list[idx].pow(2).mean().item())
            post_mse_sum += float((y_t_list[idx] - y_s).pow(2).mean().item())
            touched += 1

    spec = VQ_SCHEMES[scheme_name]
    return {
        "experts_touched": float(touched),
        "effective_bpw": spec.exact_bpw(total_params=total_params),
        "relative_output_mse": post_mse_sum / max(zero_mse_sum, 1e-12),
    }
