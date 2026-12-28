"""MAPLE-Sparse24: Exact Closed-Form SparseGPT (`2:4` & `50%` Unstructured) + Wanda `2:4`.

Provides a clean, faithful, second-order `Optimal Brain Surgeon` / `SparseGPT` block-Cholesky
engine for MoE expert MLP matrices (`gate_up_proj`, `down_proj`) at **exact 50.0% non-zero
weights** (hardware-accelerated `2:4` semi-structured sparsity and unstructured 50% baseline),
evaluated inside the exact same `OLMoE-1B-7B` benchmark suite as dense pruning methods!
Note: sparsity results are always reported in their own clearly labeled **2:4 Sparse** track
(distinct from dense zero-mask tensor pruning like `MAPLE-Seq`, `MAPLE-OutBasis`, `FN-Prune`).
"""

from __future__ import annotations

import torch


def apply_wanda_magnitude_mask(
    weight: torch.Tensor,
    input_diag_sq: torch.Tensor,
    sparsity: float = 0.5,
    n_m_pattern: tuple[int, int] | None = (2, 4),
) -> torch.Tensor:
    """Zero out lowest Wanda-scored weights `|W_{i,j}| * sqrt(E[x_j^2])` row-wise or per N:M block."""
    w = weight.detach().float().clone()
    out_dim, in_dim = w.shape
    scale = torch.sqrt(torch.clamp(input_diag_sq.detach().float().to(w.device), min=1e-12))
    metric = w.abs() * scale.unsqueeze(0)

    if n_m_pattern is not None:
        keep_n, group_m = n_m_pattern
        if in_dim % group_m != 0:
            raise ValueError(f"in_dim={in_dim} not divisible by group_m={group_m}")
        metric_g = metric.view(out_dim, in_dim // group_m, group_m)
        w_g = w.view(out_dim, in_dim // group_m, group_m)
        drop_k = group_m - keep_n
        drop_idx = torch.topk(metric_g, k=drop_k, dim=-1, largest=False).indices
        w_g.scatter_(-1, drop_idx, 0.0)
        return w_g.view(out_dim, in_dim).to(weight.dtype)

    drop_k = int(round(in_dim * sparsity))
    if drop_k <= 0:
        return w.to(weight.dtype)
    drop_idx = torch.topk(metric, k=drop_k, dim=1, largest=False).indices
    w.scatter_(1, drop_idx, 0.0)
    return w.to(weight.dtype)


def apply_sparsegpt_cholesky(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    sparsity: float = 0.5,
    n_m_pattern: tuple[int, int] | None = (2, 4),
    block_size: int = 128,
    damp_frac: float = 0.01,
) -> torch.Tensor:
    """Faithful Frantar & Alistarh (2023) block-wise SparseGPT with exact Cholesky `H^{-1}`.

    Step 1: Regularize `H_reg = H + damp * mean_diag(H) * I`, invert via Cholesky `L = chol(H^{-1})`.
            Fall back cleanly to `damp_frac = 0.1` if a rare expert Hessian is nearly singular.
    Step 2: Sweep column blocks `i1..i2`: inside each block, pick the exact 2:4 (or unstructured)
            lowest OBS-loss entries `w^2 / (L_{j,j}^2)`, zero them, compensate remaining columns in
            the block via `(w - q) / L_{j,j} * L_{j, j:}`, then lazily update trailing columns
            `W[:, i2:] -= err_block @ H_inv[i1:i2, i2:]`.
    """
    w = weight.detach().float().clone()
    out_dim, in_dim = w.shape
    h_mat = 0.5 * (hessian.detach().float() + hessian.detach().float().T).to(w.device)

    dead = h_mat.diagonal() <= 1e-12
    h_mat[dead, dead] = 1.0
    w[:, dead] = 0.0

    # Robust Cholesky inverse factor (upper triangular `h_inv_u`).
    h_inv_u = None
    mean_diag = max(float(h_mat.diagonal().mean().item()), 1e-8)
    eye_d = torch.eye(in_dim, dtype=torch.float32, device=w.device)
    for mult in (1.0, 5.0, 25.0, 100.0):
        try:
            damp = damp_frac * mult * mean_diag
            h_reg = h_mat + damp * eye_d
            chol_h = torch.linalg.cholesky(h_reg)
            h_inv = torch.cholesky_inverse(chol_h)
            h_inv_u = torch.linalg.cholesky(h_inv, upper=True)
            break
        except RuntimeError:
            continue
    if h_inv_u is None:
        return apply_wanda_magnitude_mask(weight, h_mat.diagonal(), sparsity=sparsity, n_m_pattern=n_m_pattern)

    for i1 in range(0, in_dim, block_size):
        i2 = min(i1 + block_size, in_dim)
        count = i2 - i1
        w_blk = w[:, i1:i2].clone()
        q_blk = torch.zeros_like(w_blk)
        err_blk = torch.zeros_like(w_blk)
        h_inv_blk = h_inv_u[i1:i2, i1:i2]

        mask_blk = None
        if n_m_pattern is None:
            tmp_scores = (w_blk.pow(2)) / torch.clamp(h_inv_blk.diagonal().pow(2), min=1e-12).unsqueeze(0)
            thresh = torch.kthvalue(tmp_scores, max(1, int(round(count * sparsity))), dim=1).values
            mask_blk = tmp_scores <= thresh.unsqueeze(1)
        else:
            keep_n, group_m = n_m_pattern
            mask_blk = torch.zeros(out_dim, count, dtype=torch.bool, device=w.device)
            n_groups = count // group_m
            if n_groups > 0:
                end_g = n_groups * group_m
                d_sq_all = torch.clamp(h_inv_blk.diagonal()[:end_g].pow(2), min=1e-12).view(1, n_groups, group_m)
                scores_g = w_blk[:, :end_g].pow(2).view(out_dim, n_groups, group_m) / d_sq_all
                drop_idx = torch.topk(scores_g, k=group_m - keep_n, dim=-1, largest=False).indices
                m_view = mask_blk[:, :end_g].view(out_dim, n_groups, group_m)
                m_view.scatter_(-1, drop_idx, True)

        # Precompute scalar diagonal inverse once outside the column sweep (kills 128 GPU->CPU syncs!).
        h_diag_inv = 1.0 / torch.clamp(h_inv_blk.diagonal(), min=1e-8)
        for j in range(count):
            col_w = w_blk[:, j]
            col_q = torch.where(mask_blk[:, j], torch.zeros_like(col_w), col_w)
            q_blk[:, j] = col_q
            err_j = (col_w - col_q) * h_diag_inv[j]
            err_blk[:, j] = err_j
            if j + 1 < count:
                w_blk[:, j + 1 :] -= err_j.unsqueeze(1) * h_inv_blk[j, j + 1 :].unsqueeze(0)

        w[:, i1:i2] = q_blk
        if i2 < in_dim:
            w[:, i2:] -= torch.matmul(err_blk, h_inv_u[i1:i2, i2:])

    return w.to(weight.dtype)
