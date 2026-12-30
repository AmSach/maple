"""Real Bit-Exact Byte Packing for `MAPLE-LDLQ-VQ` (`VQ4D-256` = 2.250 bpw, `VQ2D-64` = 3.250 bpw).

Eliminates any "simulated fake-quant" caveat by physically packing quantized weights into compact
`uint8` index arrays + `float16` group scales + a tiny shared `float16` codebook:
  - `VQ4D-256`: 1 `uint8` byte per 4 weights (`2.000 bpw`) + FP16 scale/64 (`0.250 bpw`) + 2 KB LUT
  - `VQ2D-64`:  3 `uint8` bytes per 4 pairs / 8 weights (`3.000 bpw`) + FP16 scale/64 (`0.250 bpw`) + 256 B LUT

Every packed bundle reports exact `raw_bytes`, `fp16_bytes`, `compression_ratio`, and `exact_bpw`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch

from maple_ldlq_vq import fit_group_vq_scales, get_vq_codebook


@dataclass
class PackedVqBundle:
    """Real byte-packed tensor representation ready for disk serialization or CUDA dequant kernels."""

    scheme_name: str
    out_dim: int
    in_dim: int
    group_size: int
    packed_indices: torch.Tensor  # uint8
    scales_fp16: torch.Tensor     # float16 [out_dim, in_dim // group_size]
    codebook_fp16: torch.Tensor   # float16 [K, vec_dim]

    def total_bytes(self, include_shared_codebook: bool = True) -> int:
        total = int(self.packed_indices.nbytes + self.scales_fp16.nbytes)
        if include_shared_codebook:
            total += int(self.codebook_fp16.nbytes)
        return total

    def fp16_dense_bytes(self) -> int:
        return int(self.out_dim * self.in_dim * 2)

    def exact_bpw(self, include_shared_codebook: bool = True) -> float:
        bits = float(self.total_bytes(include_shared_codebook=include_shared_codebook) * 8)
        return round(bits / float(max(1, self.out_dim * self.in_dim)), 6)

    def compression_ratio(self, include_shared_codebook: bool = True) -> float:
        return round(float(self.fp16_dense_bytes()) / float(max(1, self.total_bytes(include_shared_codebook))), 4)


def pack_vq4d_256(
    weight: torch.Tensor,
    group_size: int = 64,
    h_diag: torch.Tensor | None = None,
    scale_iters: int = 2,
) -> PackedVqBundle:
    """Physically pack `[out_dim, in_dim]` float weight into exact `2.250 bpw` (`uint8` + FP16 scales)."""
    out_dim, in_dim = weight.shape
    if in_dim % group_size != 0 or group_size % 4 != 0:
        raise ValueError(f"in_dim={in_dim} and group_size={group_size} must be divisible by 4 and each other")
    num_groups = in_dim // group_size
    num_vecs = group_size // 4
    device = weight.device
    codebook = get_vq_codebook("vq4d_256", device=device)

    # Reshape to [num_groups, group_size, out_dim] matching fit_group_vq_scales layout.
    w_gio = weight.detach().float().view(out_dim, num_groups, group_size).permute(1, 2, 0).contiguous()
    h_gd = None if h_diag is None else h_diag.detach().float().to(device).view(num_groups, group_size)
    scales_io, best_idx = fit_group_vq_scales(w_gio, codebook=codebook, h_diag_grp=h_gd, num_iters=scale_iters)
    # scales_io: [num_groups, 1, out_dim] -> [out_dim, num_groups]
    scales_fp16 = scales_io.squeeze(1).T.contiguous().to(torch.float16)
    # best_idx: [num_groups, num_vecs, out_dim] -> [out_dim, num_groups * num_vecs] uint8
    packed = best_idx.permute(2, 0, 1).reshape(out_dim, num_groups * num_vecs).contiguous().to(torch.uint8)
    return PackedVqBundle(
        scheme_name="vq4d_256",
        out_dim=out_dim,
        in_dim=in_dim,
        group_size=group_size,
        packed_indices=packed,
        scales_fp16=scales_fp16,
        codebook_fp16=codebook.to(torch.float16).contiguous(),
    )


def unpack_vq4d_256(bundle: PackedVqBundle, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Losslessly unpack a `VQ4D-256` byte bundle back to `[out_dim, in_dim]`."""
    out_dim, in_dim = bundle.out_dim, bundle.in_dim
    num_groups = in_dim // bundle.group_size
    num_vecs = bundle.group_size // 4
    cb = bundle.codebook_fp16.float()
    vecs = cb[bundle.packed_indices.long()].view(out_dim, num_groups, num_vecs, 4)
    scaled = vecs * bundle.scales_fp16.float().view(out_dim, num_groups, 1, 1)
    return scaled.view(out_dim, in_dim).to(out_dtype)


def pack_vq2d_64(
    weight: torch.Tensor,
    group_size: int = 64,
    h_diag: torch.Tensor | None = None,
    scale_iters: int = 2,
) -> PackedVqBundle:
    """Physically pack `[out_dim, in_dim]` float weight into exact `3.250 bpw` (4x 6-bit -> 3 `uint8` bytes)."""
    out_dim, in_dim = weight.shape
    if in_dim % group_size != 0 or group_size % 8 != 0:
        raise ValueError(f"in_dim={in_dim} and group_size={group_size} must be divisible by 8 (4 pairs per 3 bytes)")
    num_groups = in_dim // group_size
    num_pairs = group_size // 2
    device = weight.device
    codebook = get_vq_codebook("vq2d_64", device=device)

    w_gio = weight.detach().float().view(out_dim, num_groups, group_size).permute(1, 2, 0).contiguous()
    h_gd = None if h_diag is None else h_diag.detach().float().to(device).view(num_groups, group_size)
    scales_io, best_idx = fit_group_vq_scales(w_gio, codebook=codebook, h_diag_grp=h_gd, num_iters=scale_iters)
    scales_fp16 = scales_io.squeeze(1).T.contiguous().to(torch.float16)

    # Pack 4 consecutive 6-bit indices [a, b, c, d] into 3 uint8 bytes (24 bits exact, zero waste).
    idx4 = best_idx.permute(2, 0, 1).reshape(out_dim, (num_groups * num_pairs) // 4, 4).contiguous().to(torch.int32)
    a, b, c, d = idx4[..., 0], idx4[..., 1], idx4[..., 2], idx4[..., 3]
    byte0 = (a | ((b & 0x03) << 6)).to(torch.uint8)
    byte1 = (((b >> 2) & 0x0F) | ((c & 0x0F) << 4)).to(torch.uint8)
    byte2 = (((c >> 4) & 0x03) | (d << 2)).to(torch.uint8)
    packed = torch.stack([byte0, byte1, byte2], dim=-1).reshape(out_dim, -1).contiguous()
    return PackedVqBundle(
        scheme_name="vq2d_64",
        out_dim=out_dim,
        in_dim=in_dim,
        group_size=group_size,
        packed_indices=packed,
        scales_fp16=scales_fp16,
        codebook_fp16=codebook.to(torch.float16).contiguous(),
    )


def unpack_vq2d_64(bundle: PackedVqBundle, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Losslessly unpack a 3-bytes-per-8-weights `VQ2D-64` bundle back to `[out_dim, in_dim]`."""
    out_dim, in_dim = bundle.out_dim, bundle.in_dim
    num_groups = in_dim // bundle.group_size
    num_pairs = bundle.group_size // 2
    tri = bundle.packed_indices.view(out_dim, -1, 3).to(torch.int32)
    b0, b1, b2 = tri[..., 0], tri[..., 1], tri[..., 2]
    a = b0 & 0x3F
    b = ((b0 >> 6) & 0x03) | ((b1 & 0x0F) << 2)
    c = ((b1 >> 4) & 0x0F) | ((b2 & 0x03) << 4)
    d = (b2 >> 2) & 0x3F
    idx = torch.stack([a, b, c, d], dim=-1).reshape(out_dim, num_groups, num_pairs).long()
    cb = bundle.codebook_fp16.float()
    vecs = cb[idx]
    scaled = vecs * bundle.scales_fp16.float().view(out_dim, num_groups, 1, 1)
    return scaled.view(out_dim, in_dim).to(out_dtype)


def verify_packed_storage_summary(out_dim: int = 2048, in_dim: int = 2048, num_experts: int = 64) -> Dict[str, float]:
    """Return exact total byte-honest storage summary across `num_experts` matrices (1 shared codebook)."""
    dense_bytes = out_dim * in_dim * num_experts * 2
    vq4_bytes = num_experts * ((out_dim * in_dim) // 4 + (out_dim * in_dim // 64) * 2) + 256 * 4 * 2
    vq2_bytes = num_experts * ((out_dim * in_dim * 3) // 8 + (out_dim * in_dim // 64) * 2) + 64 * 2 * 2
    return {
        "fp16_bytes": float(dense_bytes),
        "vq4d_256_bytes": float(vq4_bytes),
        "vq4d_256_bpw": round(8.0 * vq4_bytes / float(out_dim * in_dim * num_experts), 6),
        "vq4d_256_ratio": round(dense_bytes / float(vq4_bytes), 4),
        "vq2d_64_bytes": float(vq2_bytes),
        "vq2d_64_bpw": round(8.0 * vq2_bytes / float(out_dim * in_dim * num_experts), 6),
        "vq2d_64_ratio": round(dense_bytes / float(vq2_bytes), 4),
    }
