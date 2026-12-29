"""CPU unit tests for `maple_gptq_awq.py`."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from maple_gptq_awq import (
    apply_gptq_matrix,
    apply_maple_gptq_awq_layer,
    fwht_last_dim,
    quantize_asym_groupwise_awq,
    quantize_fp8_e4m3_groupwise,
)


class _FusedExperts(nn.Module):
    def __init__(self, n_exp: int, hidden: int, inter: int) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(n_exp, 2 * inter, hidden) * 0.05)
        self.down_proj = nn.Parameter(torch.randn(n_exp, hidden, inter) * 0.05)


class _DummyFusedLayer(nn.Module):
    def __init__(self, n_exp: int = 4, hidden: int = 64, inter: int = 32) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(hidden, n_exp, bias=False)
        self.mlp.experts = _FusedExperts(n_exp, hidden, inter)


def test_fwht_is_orthonormal_involution() -> None:
    torch.manual_seed(0)
    tensor = torch.randn(4, 64)
    roundtrip = fwht_last_dim(fwht_last_dim(tensor))
    assert torch.allclose(roundtrip, tensor, atol=1e-4)
    assert torch.allclose(fwht_last_dim(tensor).norm(), tensor.norm(), atol=1e-4)


def test_gptq_beats_naive_rtn_on_correlated_hessian() -> None:
    torch.manual_seed(3)
    in_dim, out_dim = 64, 32
    x_raw = torch.randn(256, in_dim)
    # Create strong channel correlation so Cholesky error feedback shines.
    mix = torch.eye(in_dim) * 0.4 + 0.6 * torch.triu(torch.ones(in_dim, in_dim), diagonal=0) / 8.0
    x_corr = x_raw @ mix
    hess = (x_corr.T @ x_corr) / float(x_corr.shape[0])
    weight = torch.randn(out_dim, in_dim)
    # Add outlier channels to stress INT3 clipping.
    weight[:, 0] *= 6.0
    weight[:, 17] *= -5.0

    w_rtn = quantize_asym_groupwise_awq(weight, bits=3, group_size=64)
    w_gptq = apply_gptq_matrix(
        weight, hess, bits=3, group_size=64, actorder=True, use_awq_clip=True, use_fwht=False
    )
    w_fwht = apply_gptq_matrix(
        weight, hess, bits=3, group_size=64, actorder=True, use_awq_clip=True, use_fwht=True
    )
    y_ref = x_corr @ weight.T
    mse_rtn = float((y_ref - x_corr @ w_rtn.T).pow(2).mean().item())
    mse_gptq = float((y_ref - x_corr @ w_gptq.T).pow(2).mean().item())
    mse_fwht = float((y_ref - x_corr @ w_fwht.T).pow(2).mean().item())
    assert mse_gptq < mse_rtn
    assert mse_fwht < mse_rtn


def test_fp8_and_layer_wrapper_run_cleanly() -> None:
    torch.manual_seed(9)
    layer = _DummyFusedLayer(n_exp=4, hidden=64, inter=32)
    w0 = layer.mlp.experts.gate_up_proj.data[0].clone()
    w_fp8 = quantize_fp8_e4m3_groupwise(w0, group_size=64)
    assert float((w_fp8 - w0).abs().max().item()) < 0.02

    diag = apply_maple_gptq_awq_layer(
        layer,
        [torch.randn(32, 64)],
        num_experts=4,
        top_k=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
        bits=3,
        group_size=64,
        mode="gptq_awq",
        use_fwht=True,
    )
    assert diag["experts_touched"] >= 1.0
    assert diag["relative_output_mse"] < 0.5
