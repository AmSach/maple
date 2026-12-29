"""CPU unit tests for `maple_spqr_moe.py`."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from maple_spqr_moe import (
    apply_maple_spqr_moe_layer,
    apply_spqr_matrix,
    compute_spqr_effective_bpw,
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


def test_spqr_byte_accounting_is_exact() -> None:
    s = compute_spqr_effective_bpw(weight_bits=3, outlier_frac=0.005, group_size=64, in_dim=2048, asym=True)
    expected = 3.0 + (16.0 / 64.0) + (3.0 / 64.0) + (0.005 * 32.0) + (32.0 / 2048.0)
    assert abs(s.effective_bpw - expected) < 1e-3


def test_spqr_beats_plain_gptq_on_heavy_outliers() -> None:
    torch.manual_seed(13)
    x = torch.randn(256, 64)
    hess = (x.T @ x) / 256.0
    w = torch.randn(32, 64) * 0.1
    # Inject a few extreme weights representing syntax/math spikes.
    w[0, 3] = 9.0
    w[5, 22] = -8.5
    w[17, 41] = 10.0

    w_base, n0 = apply_spqr_matrix(w, hess, bits=2, group_size=64, outlier_frac=0.0)
    w_spqr, n1 = apply_spqr_matrix(w, hess, bits=2, group_size=64, outlier_frac=0.01)
    assert n0 == 0 and n1 > 0

    y_ref = x @ w.T
    mse_base = float((y_ref - x @ w_base.T).pow(2).mean().item())
    mse_spqr = float((y_ref - x @ w_spqr.T).pow(2).mean().item())
    # Across all 32 rows, 1% outliers cut total MSE dramatically; on outlier rows (0, 5, 17) >10x!
    assert mse_spqr < mse_base * 0.65
    spike_rows = [0, 5, 17]
    mse_spike_base = float((y_ref[:, spike_rows] - (x @ w_base.T)[:, spike_rows]).pow(2).mean().item())
    mse_spike_spqr = float((y_ref[:, spike_rows] - (x @ w_spqr.T)[:, spike_rows]).pow(2).mean().item())
    assert mse_spike_spqr < mse_spike_base * 0.10


def test_spqr_layer_wrapper_runs_cleanly() -> None:
    torch.manual_seed(19)
    layer = _DummyFusedLayer(n_exp=4, hidden=64, inter=32)
    diag = apply_maple_spqr_moe_layer(
        layer,
        [torch.randn(32, 64)],
        num_experts=4,
        top_k=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
        bits=3,
        group_size=64,
        outlier_frac=0.01,
        use_fwht=True,
        use_smooth_swiglu=True,
    )
    assert diag["experts_touched"] >= 1.0
    # Toy in_dim=64 adds 32/64=0.5 bpw row-ptr overhead (on real in_dim=2048 it is 0.0156 bpw -> ~3.63 bpw).
    assert diag["effective_bpw"] < 4.2
    assert diag["relative_output_mse"] < 0.35


def test_spqr_fwht_additive_beats_plain_fwht_gptq() -> None:
    torch.manual_seed(29)
    x = torch.randn(256, 64)
    hess = (x.T @ x) / 256.0
    w = torch.randn(32, 64) * 0.1
    w[1, 7] = 8.0
    w[9, 19] = -7.5
    w[15, 50] = 9.0

    w_plain, n0 = apply_spqr_matrix(w, hess, bits=3, group_size=64, outlier_frac=0.0, use_fwht=True)
    w_spqr, n1 = apply_spqr_matrix(w, hess, bits=3, group_size=64, outlier_frac=0.01, use_fwht=True)
    assert n0 == 0 and n1 > 0
    y_ref = x @ w.T
    mse_plain = float((y_ref - x @ w_plain.T).pow(2).mean().item())
    mse_spqr = float((y_ref - x @ w_spqr.T).pow(2).mean().item())
    assert mse_spqr < mse_plain * 0.5
