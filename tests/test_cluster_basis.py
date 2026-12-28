"""Unit tests for MAPLE-ClusterBasis and oblique weight-aware input basis."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from maple_cluster_basis import (
    choose_cluster_asymmetric_ranks,
    cluster_experts_balanced_cosine,
    compute_cluster_basis_layer_params,
    compute_weighted_input_basis,
)


def test_oblique_weighted_basis_beats_pca_on_anisotropic_weights() -> None:
    torch.manual_seed(5)
    n_tok, dim = 512, 32
    # Inputs are isotropic (`cov_in ~= I`), while `W_gu` strongly amplifies the last 8 dims!
    x = torch.randn(n_tok, dim, dtype=torch.float64)
    w_scales = torch.cat([torch.ones(24, dtype=torch.float64) * 0.1, torch.ones(8, dtype=torch.float64) * 10.0])
    w_gu = torch.randn(64, dim, dtype=torch.float64) * w_scales.unsqueeze(0)
    cov_in = x.T @ x
    m_gu = w_gu.T @ w_gu

    enc_pca, dec_pca, _cap_p = compute_weighted_input_basis(cov_in, m_gu, rank_in=8, mode="pca")
    enc_obl, dec_obl, cap_o = compute_weighted_input_basis(cov_in, m_gu, rank_in=8, mode="oblique")

    y_true = x @ w_gu.T
    y_pca = (x @ enc_pca.double()) @ (w_gu @ dec_pca.double()).T
    y_obl = (x @ enc_obl.double()) @ (w_gu @ dec_obl.double()).T
    err_pca = float((y_true - y_pca).pow(2).sum().item())
    err_obl = float((y_true - y_obl).pow(2).sum().item())

    assert cap_o > 0.99, f"Expected oblique basis to capture >99% weighted energy, got {cap_o}"
    assert err_obl < 0.01 * err_pca, f"Oblique basis should crush PCA: obl={err_obl:.2e} vs pca={err_pca:.2e}"


def test_balanced_cosine_clustering_and_param_budget() -> None:
    rng = np.random.default_rng(1)
    # 4 well-separated blocks of 4 experts each.
    centers = np.eye(4)
    sigs = np.vstack([centers[i] + 0.05 * rng.standard_normal((4, 4)) for i in range(4)])
    clusters = cluster_experts_balanced_cosine(sigs, num_clusters=4)
    assert len(clusters) == 4
    assert all(len(c) == 4 for c in clusters)
    # Each block stays intact!
    assert {tuple(c) for c in clusters} == {(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 13, 14, 15)}

    orig = 64 * 3 * 1024 * 2048
    r_in, r_out = choose_cluster_asymmetric_ranks(64, 4, 1024, 2048, orig // 2, out_to_in_ratio=0.65)
    used = compute_cluster_basis_layer_params(64, 4, 1024, 2048, r_in, r_out)
    assert used <= orig // 2
    assert used >= int(0.47 * orig)
