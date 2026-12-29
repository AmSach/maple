"""Unit tests for `maple_ldlq_vq.py`: exact byte accounting, RHT invertibility, and LDLQ-VQ beats INT2."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from maple_gptq_awq import apply_gptq_batched
from maple_ldlq_vq import (
    VQ_SCHEMES,
    apply_ldlq_vq_batched,
    apply_rht_last_dim,
    get_rademacher_signs,
    get_vq_codebook,
    invert_rht_last_dim,
)


def test_rht_exact_invertibility() -> None:
    torch.manual_seed(7)
    x = torch.randn(4, 128)
    signs = get_rademacher_signs(128, seed=1337, device=x.device)
    xr = apply_rht_last_dim(x, signs)
    rec = invert_rht_last_dim(xr, signs)
    assert torch.allclose(x, rec, atol=1e-5, rtol=1e-5)


def test_codebooks_are_antipodal_and_byte_honest() -> None:
    for name, spec in VQ_SCHEMES.items():
        cb = get_vq_codebook(name, device=torch.device("cpu"))
        assert cb.shape == (spec.num_centroids, spec.vec_dim)
        # Antipodal symmetry guarantees strictly zero global mean.
        assert float(cb.mean().abs().item()) < 1e-5
    assert VQ_SCHEMES["vq4d_256"].exact_bpw() == 2.25
    assert VQ_SCHEMES["nf2"].exact_bpw() == 2.25
    assert VQ_SCHEMES["nf3"].exact_bpw() == 3.25
    assert VQ_SCHEMES["vq2d_64"].exact_bpw() == 3.25
    assert VQ_SCHEMES["vq4d_64"].exact_bpw() == 1.75


def test_ldlq_vq4d_256_beats_fwht_gptq_int2_with_fewer_bytes() -> None:
    torch.manual_seed(11)
    # Correlated inputs (real LLM activation spectrum) + heavy-tailed outlier column.
    x = torch.randn(256, 128)
    basis = torch.randn(128, 128) / (128.0 ** 0.5)
    x = x @ (basis + torch.eye(128))
    x[:, 3] *= 6.0
    h = (x.T @ x) / x.shape[0]
    w = torch.randn(64, 128) * 0.04
    w[:, 3] *= 5.0

    w_gptq = apply_gptq_batched(
        w.unsqueeze(0), h.unsqueeze(0), bits=2, group_size=64, use_awq_clip=True, use_fwht=True, apply_row_rescale=False
    )[0]
    w_vq = apply_ldlq_vq_batched(
        w.unsqueeze(0), h.unsqueeze(0), scheme_name="vq4d_256", group_size=64, use_rht=True, scale_iters=2
    )[0]

    mse_gptq = float((x @ (w - w_gptq).T).pow(2).mean().item())
    mse_vq = float((x @ (w - w_vq).T).pow(2).mean().item())
    print(f"OUTLIER_H_MSE: fwht_gptq_int2={mse_gptq:.6e} (2.2813 bpw) | ldlq_vq4d_256={mse_vq:.6e} (2.2500 bpw) | ratio={mse_gptq / max(mse_vq, 1e-12):.2f}x")
    assert mse_vq < mse_gptq * 0.85


def test_ldlq_vq_block_feedback_beats_no_feedback_identity() -> None:
    torch.manual_seed(23)
    # Strongly correlated activations where block-4 LDLQ error propagation matters.
    z = torch.randn(256, 64)
    mix = torch.triu(torch.ones(64, 64)) * 0.15 + torch.eye(64)
    x = z @ mix
    h = (x.T @ x) / x.shape[0]
    h_id = torch.eye(64)
    w = torch.randn(64, 64) * 0.05

    w_no_fb = apply_ldlq_vq_batched(
        w.unsqueeze(0), h_id.unsqueeze(0), scheme_name="vq4d_256", group_size=64, use_rht=True
    )[0]
    w_fb = apply_ldlq_vq_batched(
        w.unsqueeze(0), h.unsqueeze(0), scheme_name="vq4d_256", group_size=64, use_rht=True
    )[0]

    mse_no = float((x @ (w - w_no_fb).T).pow(2).mean().item())
    mse_fb = float((x @ (w - w_fb).T).pow(2).mean().item())
    print(f"LDLQ_BLOCK_MSE: no_fb={mse_no:.6e} | with_ldlq={mse_fb:.6e} | ratio={mse_no / max(mse_fb, 1e-12):.2f}x")
    assert mse_fb < mse_no
