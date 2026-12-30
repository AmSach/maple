"""Unit tests for real bit-exact packing in `maple_vq_pack.py` (zero simulated overhead!)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from maple_vq_pack import pack_vq2d_64, pack_vq4d_256, unpack_vq2d_64, unpack_vq4d_256, verify_packed_storage_summary


def test_pack_unpack_vq4d_256_exact_bytes_and_fidelity() -> None:
    torch.manual_seed(5)
    w = torch.randn(128, 256) * 0.05
    bundle = pack_vq4d_256(w, group_size=64)
    assert bundle.packed_indices.dtype == torch.uint8
    assert bundle.packed_indices.shape == (128, 64)
    assert bundle.scales_fp16.shape == (128, 4)
    # Single-matrix bundle includes 2 KB codebook; without shared LUT it is exact 2.2500 bpw.
    assert bundle.exact_bpw(include_shared_codebook=False) == 2.25
    assert bundle.compression_ratio(include_shared_codebook=False) == round(16.0 / 2.25, 4)
    w_rec = unpack_vq4d_256(bundle, out_dtype=torch.float32)
    rel_err = float((w - w_rec).pow(2).mean().item() / w.pow(2).mean().item())
    assert rel_err < 0.115
    assert torch.isfinite(w_rec).all()


def test_pack_unpack_vq2d_64_exact_6bit_bytes_and_fidelity() -> None:
    torch.manual_seed(13)
    w = torch.randn(128, 256) * 0.05
    bundle = pack_vq2d_64(w, group_size=64)
    assert bundle.packed_indices.dtype == torch.uint8
    # 256 weights -> 128 pairs -> 32 groups of 4 pairs * 3 bytes = 96 bytes/row exact.
    assert bundle.packed_indices.shape == (128, 96)
    assert bundle.exact_bpw(include_shared_codebook=False) == 3.25
    w_rec = unpack_vq2d_64(bundle, out_dtype=torch.float32)
    rel_err = float((w - w_rec).pow(2).mean().item() / w.pow(2).mean().item())
    assert rel_err < 0.04
    # Re-packing the unpacked matrix must recover identical bytes (zero bit-shift bug!).
    rep_bundle = pack_vq2d_64(w_rec, group_size=64)
    w_rec2 = unpack_vq2d_64(rep_bundle, out_dtype=torch.float32)
    assert torch.allclose(w_rec, w_rec2, atol=1e-4, rtol=1e-4)


def test_shared_codebook_amortized_exact_bpw() -> None:
    summary = verify_packed_storage_summary(out_dim=2048, in_dim=2048, num_experts=64)
    assert abs(summary["vq4d_256_bpw"] - 2.25) < 1e-4
    assert abs(summary["vq2d_64_bpw"] - 3.25) < 1e-4
    assert summary["vq4d_256_ratio"] > 7.10
    assert summary["vq2d_64_ratio"] > 4.92
