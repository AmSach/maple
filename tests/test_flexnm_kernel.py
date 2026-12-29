"""Unit tests for packed n:16 1-bit bitmap storage and exact reference parity."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from maple_flexnm_kernel import (
    FlexNmPackedMoeBank,
    flexnm_linear_auto,
    flexnm_linear_ref,
    pack_flexnm_matrix,
    unpack_flexnm_matrix,
)
from maple_sparse24 import apply_wanda_magnitude_mask


def test_pack_unpack_lossless_and_exact_byte_ratios() -> None:
    torch.manual_seed(11)
    out_dim, in_dim = 64, 128
    base_w = torch.randn(out_dim, in_dim, dtype=torch.float16)
    inp_diag = torch.rand(in_dim) + 0.1

    expected_ratios = {
        3: 4.0 / 16.0,   # 25.000%
        5: 6.0 / 16.0,   # 37.500%
        6: 7.0 / 16.0,   # 43.750%
        7: 8.0 / 16.0,   # 50.000% EXACT
        8: 9.0 / 16.0,   # 56.250%
        10: 11.0 / 16.0, # 68.750%
    }
    for keep_n, exp_ratio in expected_ratios.items():
        sparse_w = apply_wanda_magnitude_mask(base_w, inp_diag, n_m_pattern=(keep_n, 16))
        packed = pack_flexnm_matrix(sparse_w, keep_n=keep_n)
        assert abs(packed.actual_byte_ratio() - exp_ratio) < 1e-9, (
            f"keep_n={keep_n}: expected {exp_ratio}, got {packed.actual_byte_ratio()}"
        )
        unpacked = unpack_flexnm_matrix(packed)
        assert torch.equal(unpacked, sparse_w), f"Lossless roundtrip mismatch for keep_n={keep_n}"

        x = torch.randn(4, in_dim, dtype=torch.float16)
        ref_y = F.linear(x, sparse_w)
        out_y = flexnm_linear_ref(x, packed)
        auto_y = flexnm_linear_auto(x, packed)
        assert torch.allclose(out_y, ref_y, atol=1e-3, rtol=1e-3)
        assert torch.allclose(auto_y, ref_y, atol=1e-3, rtol=1e-3)


def test_mixed_ratio_packed_moe_bank_exact_bytes() -> None:
    torch.manual_seed(21)
    gu = torch.randn(4, 64, 32, dtype=torch.float16)
    dn = torch.randn(4, 32, 32, dtype=torch.float16)
    # 0=dropped, 7=50.00%, 3=25.00%, 16=100.00% dense.
    bank = FlexNmPackedMoeBank.from_dense_experts(gu, dn, keep_levels=[0, 7, 3, 16])
    orig_bytes = int((gu.numel() + dn.numel()) * 2)
    expected_frac = (0.0 + 0.50 + 0.25 + 1.00) / 4.0
    actual_frac = bank.total_packed_bytes() / orig_bytes
    assert abs(actual_frac - expected_frac) < 1e-6, f"Expected {expected_frac}, got {actual_frac}"
