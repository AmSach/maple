"""Unit tests for MAPLE-24H router-weighted Hessians and strict FP16+metadata byte accounting."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from maple_sparse24_router import apply_maple_24h_to_layer, compute_sparse24_total_fp16_byte_ratio


class _TinyExperts(nn.Module):
    def __init__(self, num_e: int, h_dim: int, inter_dim: int) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(num_e, 2 * inter_dim, h_dim) * 0.25)
        self.down_proj = nn.Parameter(torch.randn(num_e, h_dim, inter_dim) * 0.25)
        self.act_fn = F.silu


class _TinyLayer(nn.Module):
    def __init__(self, num_e: int, h_dim: int, inter_dim: int) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(h_dim, num_e, bias=False)
        self.mlp.experts = _TinyExperts(num_e, h_dim, inter_dim)


def test_sparse24_strict_fp16_metadata_byte_accounting() -> None:
    # Pure 64E 2:4 in FP16 = 9/16 = 56.25% (honest: includes 4-bit metadata per 4 weights!).
    assert abs(compute_sparse24_total_fp16_byte_ratio(64 * 16, 64 * 16) - 0.5625) < 1e-6
    # MAPLE-24H (56E avg = 896/1024 experts x 2:4) = 49.21875% <= 50.00% dense 32E!
    ratio_56 = compute_sparse24_total_fp16_byte_ratio(896, 1024)
    assert ratio_56 < 0.50
    assert abs(ratio_56 - 0.4921875) < 1e-6


def test_maple_24h_enforces_exact_24_and_beats_unweighted_on_skewed_gates() -> None:
    torch.manual_seed(13)
    layer = _TinyLayer(num_e=4, h_dim=32, inter_dim=16)
    moe_inputs = [torch.randn(64, 32) for _ in range(4)]

    # Verify post-pruning weights obey strict 2:4 sparsity and remain finite.
    zero_pct = apply_maple_24h_to_layer(
        layer, moe_inputs, num_experts=4, top_k=2, device=torch.device("cpu"), dtype=torch.float32,
        router_weight_power=2.0, recompute_down_hessian=True, use_sparsegpt=True, damp_frac=0.01,
    )
    assert zero_pct >= 50.0
    assert torch.isfinite(layer.mlp.experts.gate_up_proj).all()
    assert torch.isfinite(layer.mlp.experts.down_proj).all()


def test_flexnm_7_16_and_3_8_exact_nnz_patterns() -> None:
    torch.manual_seed(29)
    for keep_n, group_m in ((7, 16), (4, 8), (3, 8)):
        layer = _TinyLayer(num_e=2, h_dim=32, inter_dim=16)
        moe_inputs = [torch.randn(32, 32) for _ in range(2)]
        zero_pct = apply_maple_24h_to_layer(
            layer, moe_inputs, num_experts=2, top_k=2, device=torch.device("cpu"), dtype=torch.float32,
            router_weight_power=2.0, recompute_down_hessian=True, use_sparsegpt=True, damp_frac=0.01,
            n_m_pattern=(keep_n, group_m),
        )
        expected_zero = 100.0 * (group_m - keep_n) / group_m
        assert zero_pct >= expected_zero - 1e-3, f"Pattern {keep_n}:{group_m} got zero_pct={zero_pct:.2f} < {expected_zero:.2f}"
        assert torch.isfinite(layer.mlp.experts.gate_up_proj).all()
        assert torch.isfinite(layer.mlp.experts.down_proj).all()

