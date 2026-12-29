"""Packed `n:16` 1-Bit Bitmap Storage & Triton Decode Kernel (`MAPLE-FlexNM`).

Turns logical `n:16` sparse FP16 weights (e.g., `7:16` at `43.75%` NNZ = **exact `50.000%`
total FP16 bytes**!) into REAL physically compressed VRAM tensors plus a fused gather-dot
decode kernel requiring zero prefix scans:
  - Because every `16`-column block keeps EXACTLY `keep_n` entries (`popcount(bitmap) == keep_n`),
    block `(row, group)` begins at constant offset `(row * num_groups + group) * keep_n`.
  - Bit `lane` (`0..15`) inside `uint16` `bitmap` maps to its packed slot via 4-op SWAR
    `popcount(bitmap & ((1 << lane) - 1))` (single-cycle `__popc` on CUDA, universal on Triton!).
  - Exact byte formula per `[out_dim, in_dim]` FP16 matrix:
      packed_bytes = out_dim * (in_dim // 16) * (keep_n * 2 + 2)
      dense_bytes  = out_dim * in_dim * 2
      ratio        = (keep_n + 1) / 16
      => `7:16` = `8/16` = **`50.000%`** | `6:16` = `43.750%` | `5:16` = `37.500%` | `3:16` = `25.000%`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    TRITON_AVAILABLE = False


@dataclass(frozen=True)
class FlexNmPackedMatrix:
    """Physically packed `keep_n:16` sparse FP16 weight matrix with constant-stride `uint16` bitmap."""

    values: torch.Tensor     # [out_dim, in_dim // 16, keep_n] float16
    bitmaps: torch.Tensor    # [out_dim, in_dim // 16] uint16 (popcount == keep_n per entry)
    out_dim: int
    in_dim: int
    keep_n: int
    group_m: int = 16

    def packed_bytes(self) -> int:
        """Exact physical storage bytes across both packed values and `uint16` bitmaps."""
        return int(self.values.numel() * self.values.element_size() + self.bitmaps.numel() * self.bitmaps.element_size())

    def dense_fp16_bytes(self) -> int:
        """Dense FP16 reference byte count for the identical logical matrix shape."""
        return int(self.out_dim * self.in_dim * 2)

    def actual_byte_ratio(self) -> float:
        """Real physical compression ratio including every bitmap metadata byte."""
        return float(self.packed_bytes()) / max(1.0, float(self.dense_fp16_bytes()))

    def to(self, device: torch.device | str) -> "FlexNmPackedMatrix":
        """Move both packed buffers to `device`."""
        return FlexNmPackedMatrix(
            values=self.values.to(device),
            bitmaps=self.bitmaps.to(device),
            out_dim=self.out_dim,
            in_dim=self.in_dim,
            keep_n=self.keep_n,
            group_m=self.group_m,
        )


def pack_flexnm_matrix(
    weight: torch.Tensor,
    keep_n: int,
    group_m: int = 16,
) -> FlexNmPackedMatrix:
    """Pack a `keep_n:16` sparse weight matrix into exact `((keep_n + 1) / 16)` physical bytes.

    Step 1: Verify shape divisibility and `0 < keep_n < group_m <= 16`.
    Step 2: For every 16-element group, pick exact `keep_n` kept lane positions (using
            nonzero entries first, breaking ties by largest magnitude so an all-zero
            row still preserves constant `keep_n` slots cleanly without corrupting stride).
    Step 3: Encode kept lane bits into a `uint16` bitmap and gather packed FP16 values.
    """
    if group_m != 16:
        raise ValueError(f"Only group_m=16 is supported for uint16 bitmaps, got {group_m}")
    if not (1 <= keep_n <= 15):
        raise ValueError(f"keep_n must be in 1..15 for packed bitmap storage, got {keep_n}")
    out_dim, in_dim = weight.shape
    if in_dim % group_m != 0:
        raise ValueError(f"in_dim={in_dim} must be divisible by 16")

    num_groups = in_dim // group_m
    w_fp16 = weight.detach().to(dtype=torch.float16).contiguous()
    w_groups = w_fp16.view(out_dim, num_groups, group_m)

    # Step 2: Select exactly keep_n indices per block (prefer strictly nonzero entries first).
    nonzero_flag = (w_groups != 0).to(torch.float32)
    tie_score = nonzero_flag * 1e6 + w_groups.float().abs()
    keep_lanes_unsorted = torch.topk(tie_score, k=keep_n, dim=-1, largest=True).indices
    keep_lanes = torch.sort(keep_lanes_unsorted, dim=-1).values  # [out_dim, num_groups, keep_n]

    # Step 3: Build uint16 bitmap (bit b set iff lane b is in keep_lanes) and gather values.
    bit_weights = (1 << torch.arange(group_m, dtype=torch.int32, device=w_fp16.device))
    selected_mask = torch.zeros((out_dim, num_groups, group_m), dtype=torch.int32, device=w_fp16.device)
    selected_mask.scatter_(2, keep_lanes, 1)
    bitmap_int32 = (selected_mask * bit_weights.view(1, 1, group_m)).sum(dim=-1)
    bitmaps_u16 = bitmap_int32.to(torch.uint16).contiguous()
    packed_vals = torch.gather(w_groups, dim=2, index=keep_lanes).contiguous()

    return FlexNmPackedMatrix(
        values=packed_vals,
        bitmaps=bitmaps_u16,
        out_dim=out_dim,
        in_dim=in_dim,
        keep_n=keep_n,
        group_m=group_m,
    )


def unpack_flexnm_matrix(packed: FlexNmPackedMatrix) -> torch.Tensor:
    """Losslessly reconstruct the logical `[out_dim, in_dim]` FP16 weight from packed buffers."""
    num_groups = packed.in_dim // packed.group_m
    bit_shifts = torch.arange(packed.group_m, dtype=torch.int32, device=packed.bitmaps.device)
    bitmap_i32 = packed.bitmaps.to(torch.int32).unsqueeze(-1)  # [out, G, 1]
    lane_bits = (bitmap_i32 >> bit_shifts.view(1, 1, packed.group_m)) & 1  # [out, G, 16]

    # Exact prefix rank among kept entries in each 16-lane block (strictly < keep_n on active lanes).
    prefix_rank = torch.cumsum(lane_bits, dim=-1) - 1
    safe_rank = torch.clamp(prefix_rank, min=0, max=packed.keep_n - 1).to(torch.long)
    gathered = torch.gather(packed.values, dim=2, index=safe_rank)
    dense_groups = torch.where(lane_bits.bool(), gathered, torch.zeros_like(gathered))
    return dense_groups.reshape(packed.out_dim, packed.in_dim).contiguous()


def flexnm_linear_ref(
    activations: torch.Tensor,
    packed: FlexNmPackedMatrix,
) -> torch.Tensor:
    """Exact pure-PyTorch reference forward pass (`activations @ W_unpacked.T`)."""
    dense_w = unpack_flexnm_matrix(packed).to(dtype=activations.dtype, device=activations.device)
    return F.linear(activations, dense_w)


if TRITON_AVAILABLE:

    @triton.jit
    def _swar_popcount16(bits_i32):
        # Universal 4-instruction 16-bit popcount working on all Triton/GPU targets without libdevice.
        bits_i32 = (bits_i32 & 0x5555) + ((bits_i32 >> 1) & 0x5555)
        bits_i32 = (bits_i32 & 0x3333) + ((bits_i32 >> 2) & 0x3333)
        bits_i32 = (bits_i32 & 0x0F0F) + ((bits_i32 >> 4) & 0x0F0F)
        return (bits_i32 + (bits_i32 >> 8)) & 0x1F

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_R": 4, "BLOCK_G": 16}, num_warps=4),
            triton.Config({"BLOCK_R": 8, "BLOCK_G": 16}, num_warps=4),
            triton.Config({"BLOCK_R": 16, "BLOCK_G": 8}, num_warps=4),
            triton.Config({"BLOCK_R": 8, "BLOCK_G": 32}, num_warps=8),
            triton.Config({"BLOCK_R": 16, "BLOCK_G": 16}, num_warps=8),
        ],
        key=["out_dim", "num_groups", "keep_n"],
    )
    @triton.jit
    def _flexnm_gemv_kernel(
        x_ptr,          # [in_dim] float16
        vals_ptr,       # [out_dim, num_groups, keep_n] float16 (flat contiguous)
        bm_ptr,         # [out_dim, num_groups] uint16
        y_ptr,          # [out_dim] float16
        out_dim,
        in_dim,
        num_groups,
        keep_n: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        r_valid = rows < out_dim
        lanes = tl.arange(0, 16)
        lane_bit = 1 << lanes
        prefix_mask = lane_bit - 1

        acc = tl.zeros((BLOCK_R,), dtype=tl.float32)
        row_bm_base = rows * num_groups
        row_val_base = row_bm_base * keep_n

        for g0 in range(0, num_groups, BLOCK_G):
            gs = g0 + tl.arange(0, BLOCK_G)
            g_valid = gs < num_groups

            # Load x once for all BLOCK_R rows in this tile
            x_offset = gs[:, None] * 16 + lanes[None, :]
            x_tile = tl.load(x_ptr + x_offset, mask=g_valid[:, None], other=0.0).to(tl.float32)

            # Load bitmaps [BLOCK_R, BLOCK_G]
            bm_offset = row_bm_base[:, None] + gs[None, :]
            rg_valid = r_valid[:, None] & g_valid[None, :]
            bm_u16 = tl.load(bm_ptr + bm_offset, mask=rg_valid, other=0)
            bm_i32 = bm_u16.to(tl.int32)[:, :, None]  # [BLOCK_R, BLOCK_G, 1]

            is_kept = (bm_i32 & lane_bit[None, None, :]) != 0
            slot_rank = _swar_popcount16(bm_i32 & prefix_mask[None, None, :])
            val_offset = row_val_base[:, None, None] + gs[None, :, None] * keep_n + slot_rank
            w_tile = tl.load(
                vals_ptr + val_offset,
                mask=rg_valid[:, :, None] & is_kept,
                other=0.0,
            ).to(tl.float32)

            acc += tl.sum(tl.sum(w_tile * x_tile[None, :, :], axis=2), axis=1)

        tl.store(y_ptr + rows, acc.to(tl.float16), mask=r_valid)


_CUDA_FLEXNM_EXT = None
_CUDA_FLEXNM_TRIED = False


def _get_cuda_flexnm_ext():
    """Compile and cache the 128-bit coalesced `uint4` CUDA GEMV extension for `7:16`."""
    global _CUDA_FLEXNM_EXT, _CUDA_FLEXNM_TRIED
    if _CUDA_FLEXNM_TRIED:
        return _CUDA_FLEXNM_EXT
    _CUDA_FLEXNM_TRIED = True
    if not torch.cuda.is_available():
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        cuda_src = r"""
#include <cuda_fp16.h>
#include <torch/extension.h>

__global__ void flexnm_7_16_gemv_kernel(
    const __half* __restrict__ x,
    const uint4* __restrict__ w_u4,
    __half* __restrict__ y,
    int out_dim,
    int in_dim,
    int num_groups
) {
    extern __shared__ __half s_x[];
    for (int i = threadIdx.x; i < in_dim; i += blockDim.x) {
        s_x[i] = x[i];
    }
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp_id;
    if (r >= out_dim) return;

    const uint4* row_u4 = w_u4 + (size_t)r * (size_t)num_groups;
    float acc = 0.0f;

    for (int g = lane; g < num_groups; g += 32) {
        uint4 chunk = row_u4[g];
        const uint16_t* raw = reinterpret_cast<const uint16_t*>(&chunk);
        uint32_t m = (uint32_t)raw[0];
        const __half* vals = reinterpret_cast<const __half*>(&raw[1]);
        const __half* xg = s_x + (g << 4);

        #pragma unroll
        for (int k = 0; k < 7; ++k) {
            int bit = __ffs(m) - 1;
            if (bit >= 0) {
                acc = fmaf(__half2float(vals[k]), __half2float(xg[bit]), acc);
                m &= (m - 1);
            }
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, offset);
    }
    if (lane == 0) {
        y[r] = __float2half(acc);
    }
}

torch::Tensor flexnm_7_16_gemv_cuda(torch::Tensor x, torch::Tensor w_interleaved) {
    int out_dim = w_interleaved.size(0);
    int num_groups = w_interleaved.size(1);
    int in_dim = num_groups * 16;
    auto y = torch::empty({out_dim}, x.options());
    int blocks = (out_dim + 3) / 4;
    size_t smem = (size_t)in_dim * sizeof(__half);
    flexnm_7_16_gemv_kernel<<<blocks, 128, smem>>>(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const uint4*>(w_interleaved.data_ptr<int16_t>()),
        reinterpret_cast<__half*>(y.data_ptr<at::Half>()),
        out_dim,
        in_dim,
        num_groups
    );
    return y;
}
"""
        _CUDA_FLEXNM_EXT = load_inline(
            name="maple_flexnm_7_16_ext",
            cpp_sources="torch::Tensor flexnm_7_16_gemv_cuda(torch::Tensor x, torch::Tensor w_interleaved);",
            cuda_sources=cuda_src,
            functions=["flexnm_7_16_gemv_cuda"],
            with_cuda=True,
            extra_cuda_cflags=["-O3", "--use_fast_math"],
        )
    except Exception:
        _CUDA_FLEXNM_EXT = None
    return _CUDA_FLEXNM_EXT


def flexnm_gemv_triton(
    x_vec: torch.Tensor,
    packed: FlexNmPackedMatrix,
    block_groups: int = 8,
) -> torch.Tensor:
    """Run fused CUDA `uint4` (for `7:16`) or Triton `n:16` bitmap GEMV for decode tokens."""
    if x_vec.device.type != "cuda":
        return flexnm_linear_ref(x_vec, packed)
    squeeze_out = x_vec.ndim == 1
    x_1d = x_vec.reshape(-1).to(dtype=torch.float16).contiguous()
    if x_1d.numel() != packed.in_dim:
        return flexnm_linear_ref(x_vec, packed)

    if packed.keep_n == 7 and packed.group_m == 16 and packed.in_dim <= 8192:
        ext = _get_cuda_flexnm_ext()
        if ext is not None:
            interleaved = getattr(packed, "_interleaved_7_16", None)
            if interleaved is None:
                interleaved = torch.cat(
                    [packed.bitmaps.view(torch.int16).unsqueeze(-1), packed.values.view(torch.int16)],
                    dim=-1,
                ).contiguous()
                object.__setattr__(packed, "_interleaved_7_16", interleaved)
            y_out = ext.flexnm_7_16_gemv_cuda(x_1d, interleaved)
            return y_out if squeeze_out else y_out.unsqueeze(0)

    if not TRITON_AVAILABLE:
        return flexnm_linear_ref(x_vec, packed)

    num_groups = packed.in_dim // 16
    y_out = torch.empty((packed.out_dim,), dtype=torch.float16, device=x_vec.device)
    grid = lambda meta: (triton.cdiv(packed.out_dim, meta["BLOCK_R"]),)
    _flexnm_gemv_kernel[grid](
        x_1d,
        packed.values,
        packed.bitmaps,
        y_out,
        packed.out_dim,
        packed.in_dim,
        num_groups,
        keep_n=packed.keep_n,
    )
    return y_out if squeeze_out else y_out.unsqueeze(0)


def flexnm_linear_auto(
    activations: torch.Tensor,
    packed: FlexNmPackedMatrix,
) -> torch.Tensor:
    """Dispatch single-token CUDA decode to fused Triton `n:16` kernel; larger batches to ref."""
    if TRITON_AVAILABLE and activations.device.type == "cuda" and activations.numel() == packed.in_dim:
        return flexnm_gemv_triton(activations, packed).reshape(*activations.shape[:-1], packed.out_dim)
    return flexnm_linear_ref(activations, packed)


class FlexNmPackedMoeBank:
    """Pack an entire MoE expert bank supporting mixed per-expert levels (`0=drop`, `1..15`, `16=dense`)."""

    def __init__(
        self,
        keep_levels: Sequence[int],
        packed_gate_up: Sequence[FlexNmPackedMatrix | torch.Tensor | None],
        packed_down: Sequence[FlexNmPackedMatrix | torch.Tensor | None],
    ) -> None:
        self.keep_levels = [int(v) for v in keep_levels]
        self.packed_gate_up = list(packed_gate_up)
        self.packed_down = list(packed_down)

    def total_packed_bytes(self) -> int:
        total = 0
        for gu, dn in zip(self.packed_gate_up, self.packed_down):
            for obj in (gu, dn):
                if isinstance(obj, FlexNmPackedMatrix):
                    total += obj.packed_bytes()
                elif isinstance(obj, torch.Tensor):
                    total += int(obj.numel() * obj.element_size())
        return total

    @classmethod
    def from_dense_experts(
        cls,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        keep_levels: Sequence[int],
    ) -> "FlexNmPackedMoeBank":
        p_gu: List[FlexNmPackedMatrix | torch.Tensor | None] = []
        p_dn: List[FlexNmPackedMatrix | torch.Tensor | None] = []
        for eid, lvl in enumerate(keep_levels):
            lvl_i = int(lvl)
            if lvl_i <= 0:
                p_gu.append(None)
                p_dn.append(None)
            elif lvl_i >= 16:
                p_gu.append(gate_up_proj[eid].detach().to(torch.float16).contiguous())
                p_dn.append(down_proj[eid].detach().to(torch.float16).contiguous())
            else:
                p_gu.append(pack_flexnm_matrix(gate_up_proj[eid], keep_n=lvl_i))
                p_dn.append(pack_flexnm_matrix(down_proj[eid], keep_n=lvl_i))
        return cls(keep_levels, p_gu, p_dn)


def benchmark_flexnm_cuda(
    out_dim: int = 2048,
    in_dim: int = 2048,
    keep_n: int = 7,
    iters: int = 100,
) -> Dict[str, float]:
    """Measure real CUDA VRAM footprint and single-token decode latency vs dense FP16."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for benchmark_flexnm_cuda")
    import time

    device = torch.device("cuda:0")
    w_dense = torch.randn(out_dim, in_dim, dtype=torch.float16, device=device)
    x_vec = torch.randn(1, in_dim, dtype=torch.float16, device=device)
    packed = pack_flexnm_matrix(w_dense, keep_n=keep_n)

    # Warmup
    for _ in range(10):
        _ = F.linear(x_vec, w_dense)
        _ = flexnm_gemv_triton(x_vec, packed)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        y_ref = F.linear(x_vec, w_dense)
    torch.cuda.synchronize()
    dense_ms = 1000.0 * (time.perf_counter() - t0) / iters

    t1 = time.perf_counter()
    for _ in range(iters):
        y_tri = flexnm_gemv_triton(x_vec, packed)
    torch.cuda.synchronize()
    packed_ms = 1000.0 * (time.perf_counter() - t1) / iters

    y_exact = flexnm_linear_ref(x_vec, packed)
    max_abs_err = float((y_tri.float() - y_exact.float()).abs().max().item())
    return {
        "dense_bytes": float(packed.dense_fp16_bytes()),
        "packed_bytes": float(packed.packed_bytes()),
        "byte_ratio": round(packed.actual_byte_ratio(), 4),
        "dense_gemv_ms": round(dense_ms, 4),
        "triton_gemv_ms": round(packed_ms, 4),
        "speedup_x": round(dense_ms / max(packed_ms, 1e-9), 3),
        "max_abs_err_vs_ref": round(max_abs_err, 5),
        "triton_enabled": float(TRITON_AVAILABLE),
        "cuda_u4_enabled": float(_get_cuda_flexnm_ext() is not None),
    }
