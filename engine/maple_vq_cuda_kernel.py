"""Fused Coalesced CUDA GEMV Kernel for Real Byte-Packed `VQ4D-256` (2.250 bpw = 7.11x smaller).

Memory layout (matches `maple_vq_pack.pack_vq4d_256` bit-for-bit):
  - `packed_indices`: `uint8[out_dim, in_dim // 4]` (1 byte = 4 weights)
  - `scales_fp16`:    `float16[out_dim, in_dim // 64]` (1 FP16 scale per 64 weights)
  - `codebook_fp16`:  `float16[256, 4]` (2 KB shared across all layers and experts)

Kernel design (`vq4d_256_gemv_cuda`):
  - Block loads the shared `[256, 4]` codebook into `__shared__ float4 cb_s[256]` (4 KB)
    and caches the input vector `x[in_dim]` into `__shared__ float x_s[in_dim]` once per CTA.
  - Each warp (`32` threads) computes one output row using 100%-coalesced 128-byte warp reads
    (`uint32` = 4 bytes = 16 weights/thread -> 4 threads = 1 exact 64-weight scale group).
  - Returns exact FP16 output `y[out_dim]` matching `unpack_vq4d_256(bundle) @ x`.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

from maple_vq_pack import PackedVqBundle, pack_vq4d_256, unpack_vq4d_256

_CUDA_SOURCE = r"""
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

namespace {

constexpr int WARP_SIZE = 32;
constexpr int WARPS_PER_BLOCK = 4;
constexpr int THREADS_PER_BLOCK = WARP_SIZE * WARPS_PER_BLOCK;

__global__ void vq4d_256_gemv_kernel(
    const uint32_t* __restrict__ packed_u32,
    const __half* __restrict__ scales_fp16,
    const __half* __restrict__ codebook_fp16,
    const __half* __restrict__ x_fp16,
    __half* __restrict__ y_fp16,
    int out_dim,
    int in_dim,
    int group_size
) {
    extern __shared__ float smem[];
    // First 256 * 4 floats = universal VQ4D-256 codebook (4 KB); rest = input vector x[in_dim].
    float4* cb_s = reinterpret_cast<float4*>(smem);
    float* x_s = smem + 1024;

    int tid = threadIdx.x;
    for (int i = tid; i < 256; i += THREADS_PER_BLOCK) {
        int base = i * 4;
        cb_s[i] = make_float4(
            __half2float(codebook_fp16[base + 0]),
            __half2float(codebook_fp16[base + 1]),
            __half2float(codebook_fp16[base + 2]),
            __half2float(codebook_fp16[base + 3])
        );
    }
    for (int i = tid; i < in_dim; i += THREADS_PER_BLOCK) {
        x_s[i] = __half2float(x_fp16[i]);
    }
    __syncthreads();

    int warp_id = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= out_dim) {
        return;
    }

    int in_u32 = in_dim >> 4;          // 16 weights per uint32 (4 bytes * 4 weights/byte).
    int num_groups = in_dim / group_size;
    int u32_per_group = group_size >> 4;

    const uint32_t* row_p = packed_u32 + static_cast<size_t>(row) * in_u32;
    const __half* row_s = scales_fp16 + static_cast<size_t>(row) * num_groups;

    float acc = 0.0f;
    // Step across row with 32 threads reading 128 contiguous bytes per transaction.
    for (int u_idx = lane; u_idx < in_u32; u_idx += WARP_SIZE) {
        uint32_t word = row_p[u_idx];
        float sc = __half2float(row_s[u_idx / u32_per_group]);

        int x_base = u_idx << 4;
        float4 c0 = cb_s[word & 0xFFu];
        float4 c1 = cb_s[(word >> 8) & 0xFFu];
        float4 c2 = cb_s[(word >> 16) & 0xFFu];
        float4 c3 = cb_s[(word >> 24) & 0xFFu];

        float local_sum =
            c0.x * x_s[x_base + 0]  + c0.y * x_s[x_base + 1]  + c0.z * x_s[x_base + 2]  + c0.w * x_s[x_base + 3] +
            c1.x * x_s[x_base + 4]  + c1.y * x_s[x_base + 5]  + c1.z * x_s[x_base + 6]  + c1.w * x_s[x_base + 7] +
            c2.x * x_s[x_base + 8]  + c2.y * x_s[x_base + 9]  + c2.z * x_s[x_base + 10] + c2.w * x_s[x_base + 11] +
            c3.x * x_s[x_base + 12] + c3.y * x_s[x_base + 13] + c3.z * x_s[x_base + 14] + c3.w * x_s[x_base + 15];
        acc += sc * local_sum;
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) {
        y_fp16[row] = __float2half(acc);
    }
}

}  // namespace

torch::Tensor vq4d_256_gemv_cuda(
    torch::Tensor packed_u8,
    torch::Tensor scales_fp16,
    torch::Tensor codebook_fp16,
    torch::Tensor x_fp16,
    int group_size
) {
    int out_dim = static_cast<int>(packed_u8.size(0));
    int in_dim = static_cast<int>(packed_u8.size(1)) * 4;
    auto y = torch::empty({out_dim}, x_fp16.options().dtype(torch::kFloat16));
    int blocks = (out_dim + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    size_t smem_bytes = static_cast<size_t>(1024 + in_dim) * sizeof(float);

    vq4d_256_gemv_kernel<<<blocks, THREADS_PER_BLOCK, smem_bytes>>>(
        reinterpret_cast<const uint32_t*>(packed_u8.data_ptr<uint8_t>()),
        reinterpret_cast<const __half*>(scales_fp16.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(codebook_fp16.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(x_fp16.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(y.data_ptr<at::Half>()),
        out_dim,
        in_dim,
        group_size
    );
    return y;
}
"""

_CPP_DECL = """
torch::Tensor vq4d_256_gemv_cuda(
    torch::Tensor packed_u8,
    torch::Tensor scales_fp16,
    torch::Tensor codebook_fp16,
    torch::Tensor x_fp16,
    int group_size
);
"""

_COMPILED_EXT: Optional[Any] = None


def load_vq4d_cuda_extension() -> Any:
    """Compile (once per process) and return the fused `VQ4D-256` CUDA GEMV extension."""
    global _COMPILED_EXT
    if _COMPILED_EXT is not None:
        return _COMPILED_EXT
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to compile vq4d_256_gemv_cuda")
    from torch.utils.cpp_extension import load_inline

    _COMPILED_EXT = load_inline(
        name="maple_vq4d_256_gemv_ext",
        cpp_sources=_CPP_DECL,
        cuda_sources=_CUDA_SOURCE,
        functions=["vq4d_256_gemv_cuda"],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )
    return _COMPILED_EXT


def vq4d_256_gemv_ref(bundle: PackedVqBundle, x: torch.Tensor) -> torch.Tensor:
    """Exact CPU/GPU reference output for verifying `vq4d_256_gemv_cuda` parity."""
    w_rec = unpack_vq4d_256(bundle, out_dtype=torch.float32)
    return F.linear(x.float().unsqueeze(0), w_rec).squeeze(0).to(x.dtype)


def benchmark_vq4d_256_cold_l2(
    out_dim: int = 2048,
    in_dim: int = 2048,
    group_size: int = 64,
    bank_size: int = 8,
    warmup: int = 20,
    iters: int = 100,
) -> Dict[str, Any]:
    """Cold-L2 streaming benchmark comparing real `2.250 bpw` `VQ4D-256` CUDA GEMV vs dense FP16 cuBLAS."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for cold-L2 benchmark")
    ext = load_vq4d_cuda_extension()
    device = torch.device("cuda:0")
    torch.manual_seed(0)

    dense_bank = [torch.randn(out_dim, in_dim, device=device, dtype=torch.float16) * 0.04 for _ in range(bank_size)]
    packed_bank = [pack_vq4d_256(w, group_size=group_size) for w in dense_bank]
    x_vec = torch.randn(in_dim, device=device, dtype=torch.float16)

    # Parity check against exact unpack reference on bank[0].
    y_cuda = ext.vq4d_256_gemv_cuda(
        packed_bank[0].packed_indices,
        packed_bank[0].scales_fp16,
        packed_bank[0].codebook_fp16,
        x_vec,
        group_size,
    )
    y_ref = vq4d_256_gemv_ref(packed_bank[0], x_vec)
    max_abs_err = float((y_cuda.float() - y_ref.float()).abs().max().item())

    for idx in range(warmup):
        bi = idx % bank_size
        _ = F.linear(x_vec, dense_bank[bi])
        _ = ext.vq4d_256_gemv_cuda(
            packed_bank[bi].packed_indices,
            packed_bank[bi].scales_fp16,
            packed_bank[bi].codebook_fp16,
            x_vec,
            group_size,
        )
    torch.cuda.synchronize()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    ev_s.record()
    for idx in range(iters):
        _ = F.linear(x_vec, dense_bank[idx % bank_size])
    ev_e.record()
    torch.cuda.synchronize()
    dense_ms = float(ev_s.elapsed_time(ev_e)) / float(iters)

    ev_s.record()
    for idx in range(iters):
        bi = idx % bank_size
        _ = ext.vq4d_256_gemv_cuda(
            packed_bank[bi].packed_indices,
            packed_bank[bi].scales_fp16,
            packed_bank[bi].codebook_fp16,
            x_vec,
            group_size,
        )
    ev_e.record()
    torch.cuda.synchronize()
    vq_ms = float(ev_s.elapsed_time(ev_e)) / float(iters)

    fp16_bytes = dense_bank[0].nbytes
    vq_bytes = packed_bank[0].total_bytes(include_shared_codebook=False)
    return {
        "shape": f"{out_dim}x{in_dim}",
        "gpu": torch.cuda.get_device_name(device),
        "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "bank_size": bank_size,
        "fp16_bytes": fp16_bytes,
        "vq4d_bytes": vq_bytes,
        "real_compression_ratio": round(fp16_bytes / float(vq_bytes), 4),
        "real_bpw": packed_bank[0].exact_bpw(include_shared_codebook=False),
        "dense_fp16_ms": round(dense_ms, 5),
        "vq4d_256_ms": round(vq_ms, 5),
        "speedup_vs_fp16": round(dense_ms / max(vq_ms, 1e-9), 4),
        "max_abs_err": round(max_abs_err, 6),
        "effective_gbps_fp16": round((fp16_bytes / 1e9) / max(dense_ms / 1e3, 1e-9), 2),
        "effective_gbps_vq_equiv": round((fp16_bytes / 1e9) / max(vq_ms / 1e3, 1e-9), 2),
    }
