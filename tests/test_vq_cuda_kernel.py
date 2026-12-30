"""CPU parity/sanity tests for `maple_vq_cuda_kernel.py` (reference math + kernel layout check)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from maple_vq_cuda_kernel import _CUDA_SOURCE, vq4d_256_gemv_ref
from maple_vq_pack import pack_vq4d_256, unpack_vq4d_256


def test_vq4d_gemv_ref_matches_manual_uint32_unpack() -> None:
    torch.manual_seed(19)
    w = torch.randn(16, 128) * 0.05
    x = torch.randn(128) * 0.5
    bundle = pack_vq4d_256(w, group_size=64)
    y_ref = vq4d_256_gemv_ref(bundle, x)

    # Emulate the exact uint32 bit-shift extraction inside vq4d_256_gemv_kernel row-by-row.
    cb = bundle.codebook_fp16.float()
    packed = bundle.packed_indices.long()
    scales = bundle.scales_fp16.float()
    y_sim = torch.zeros(16)
    for row in range(16):
        acc = 0.0
        for u_idx in range(128 // 16):
            b0 = int(packed[row, u_idx * 4 + 0])
            b1 = int(packed[row, u_idx * 4 + 1])
            b2 = int(packed[row, u_idx * 4 + 2])
            b3 = int(packed[row, u_idx * 4 + 3])
            sc = float(scales[row, u_idx // 4])
            x_base = u_idx * 16
            vals = torch.cat([cb[b0], cb[b1], cb[b2], cb[b3]], dim=0)
            acc += sc * float((vals * x[x_base : x_base + 16]).sum().item())
        y_sim[row] = acc

    assert torch.allclose(y_ref, y_sim, atol=1e-5, rtol=1e-5)
    assert y_ref.shape == (16,)


def test_cuda_source_has_matching_signatures_and_no_dashes() -> None:
    assert "vq4d_256_gemv_kernel" in _CUDA_SOURCE
    assert "vq4d_256_gemv_cuda" in _CUDA_SOURCE
    assert "__shfl_down_sync" in _CUDA_SOURCE
    assert "\u2014" not in _CUDA_SOURCE and "\u2013" not in _CUDA_SOURCE
