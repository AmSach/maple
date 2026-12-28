"""
Unit tests for Qwen4-35B-A3B layer-wise MAPLE v2 Gram profiler & comparator.
Runs purely on CPU with tiny synthetic tensors matching Qwen4 softmax+top-k+SiLU MoE math.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "engine"))

from colab_qwen4_maple_v2 import compare_qwen4_methods_on_stats, compute_exact_qwen4_layer_stats


def test_qwen4_layer_stats_exact_and_maple_v2_wins() -> None:
    torch.manual_seed(11)
    num_tokens = 64
    hidden_dim = 16
    num_experts = 12
    d_ff = 8
    top_k = 4

    # Construct hidden states and expert weights where experts 0..5 share identical direction
    # (redundant high-norm copies that fool mean REAP) and experts 6..11 are distinct specialists.
    hidden_states = torch.randn(num_tokens, hidden_dim, dtype=torch.bfloat16)
    router_w = torch.randn(num_experts, hidden_dim, dtype=torch.float32) * 0.4
    gu_w = torch.randn(num_experts, 2 * d_ff, hidden_dim, dtype=torch.bfloat16) * 0.5
    shared_dn = torch.randn(hidden_dim, d_ff, dtype=torch.bfloat16) * 0.8
    dn_w = torch.randn(num_experts, hidden_dim, d_ff, dtype=torch.bfloat16) * 0.5
    for idx in range(6):
        dn_w[idx] = shared_dn
        gu_w[idx] = gu_w[0]
        router_w[idx] = router_w[0] + 0.01 * torch.randn(hidden_dim)

    stats = compute_exact_qwen4_layer_stats(
        layer_idx=0,
        router_weight=router_w,
        gate_up_proj=gu_w,
        down_proj=dn_w,
        hidden_states_cpu=hidden_states,
        top_k=top_k,
        norm_topk=True,
        chunk_tokens=16,
        device=torch.device("cpu"),
    )
    assert stats.gram.shape == (1, num_experts, num_experts)
    assert np.allclose(stats.gram[0], stats.gram[0].T, atol=1e-6)
    assert np.isclose(stats.gram[0].sum(), stats.target_energy[0], rtol=1e-5)

    report = compare_qwen4_methods_on_stats([stats], k_values=[6], ridge_lambda=1e-3, alpha_min=0.5, alpha_max=8.0)
    k6 = report["k_results"]["6"]
    assert k6["maple_v2_ridge"]["mean_gram_err_comp"] <= k6["maple_v2_ridge"]["mean_gram_err_raw"] + 1e-6
    assert k6["maple_v2_ridge"]["mean_gram_err_comp"] <= k6["maple_v2_gram"]["mean_gram_err_raw"] + 1e-6
    assert k6["maple_v2_gram"]["mean_gram_err_raw"] <= k6["reap_mean"]["mean_gram_err_raw"] + 1e-6
    assert k6["maple_v2_gram"]["mean_gram_err_raw"] <= k6["freq"]["mean_gram_err_raw"] + 1e-6
