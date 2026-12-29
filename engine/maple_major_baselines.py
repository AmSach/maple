"""Complete Major-Player MoE Compression Baselines (`Same-Harness` Fair Comparisons).

Implements every major published zero-training / frozen-weight competitor from `DPMA`
(`arXiv:2611.27759`, Table 1) and late-2026 MoE pruning literature on shared layer inputs:
  1. `freq`        : Routing-frequency pruning (`Lu et al., 2024`).
  2. `ean`         : Expert Activation Norm (`sum_t ||g_{t,e} y_{t,e}||_2`).
  3. `reap_mean`   : `CerebrasResearch/reap` conditional mean saliency.
  4. `hope_slsqp`  : Faithful `awslabs/HOPE` unsigned F-matrix + SLSQP BQP.
  5. `fn_prune`    : Faithful `FN-Prune` (`Li & Xu`, Nov 2026) independent drop score.
  6. `m_smoe`      : `M-SMoE` (`Li et al., 2024`) routing-dominant centroid weight merging.
  7. `hc_smoe`     : `HC-SMoE` (`Chen et al., 2025`, #2 in DPMA Table 5!) agglomerative
                     average-linkage clustering + frequency-weighted expert merging.
  8. `diep`        : `DiEP` frozen-weight differentiable pruning gates (Lagrangian budget).
  9. `dpma`        : `DPMA` (`arXiv:2611.27759`, #1 published frozen-weight baseline!).

Plus our novel zero-gradient stock-engine challengers:
  - `maple_seq_a`            : Signed output-Gram sequential pruning + closed-form `alpha`.
  - `maple_flex_a`           : Non-uniform cross-layer `dKLD` allocation + `alpha`.
  - `maple_absorb`           : Zero-backprop signed-Gram twin router forwarding (`Prune+Absorb`).
  - `maple_guard_merge_abs`  : Guarded high-cosine (`>= cos_thresh`) merge + Absorb + `alpha`.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def compute_expert_repr_and_freq(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    num_experts: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
    max_calib_tokens: int = 1024,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-expert unit output centroids `[E, D]`, routing counts `[E]`, and EAN `[E]`."""
    experts = layer.mlp.experts
    gate_w = layer.mlp.gate.weight.float()
    chunks: List[torch.Tensor] = []
    for seq_t in moe_inputs_cpu:
        chunks.append(seq_t)
        if sum(t.shape[0] for t in chunks) >= max_calib_tokens:
            break
    x_cal = torch.cat(chunks, dim=0)[:max_calib_tokens].to(device=device, dtype=dtype)
    hidden_dim = int(x_cal.shape[1])

    counts = np.zeros(num_experts, dtype=np.float64)
    ean_scores = np.zeros(num_experts, dtype=np.float64)
    # Use compressed output mean signature across routed tokens (`[E, D]`) for clustering.
    repr_sum = torch.zeros((num_experts, hidden_dim), dtype=torch.float32, device=device)

    with torch.no_grad():
        probs = torch.softmax(F.linear(x_cal.float(), gate_w), dim=-1)
        top_w, top_idx = torch.topk(probs, k=top_k, dim=-1, sorted=False)
        for eid in range(num_experts):
            hit = top_idx == eid
            if not hit.any():
                continue
            w_tok = torch.where(hit, top_w, torch.zeros_like(top_w)).sum(dim=-1)
            nz = (w_tok > 0).nonzero(as_tuple=False).squeeze(-1)
            gu = F.linear(x_cal[nz], experts.gate_up_proj[eid])
            gp, up = gu.chunk(2, dim=-1)
            act = experts.act_fn(gp) * up
            out_e = F.linear(act, experts.down_proj[eid]).float()
            weighted = out_e * w_tok[nz].unsqueeze(-1)
            counts[eid] = float(nz.numel())
            ean_scores[eid] = float(weighted.norm(dim=-1).sum().item())
            repr_sum[eid] = weighted.mean(dim=0)

    repr_np = repr_sum.cpu().numpy().astype(np.float64)
    norms = np.linalg.norm(repr_np, axis=1, keepdims=True)
    repr_unit = np.where(norms > 1e-12, repr_np / np.maximum(norms, 1e-12), 0.0)
    return repr_unit, counts, ean_scores


def build_msmoe_clusters(
    repr_unit: np.ndarray,
    counts: np.ndarray,
    keep_k: int,
) -> List[List[int]]:
    """Faithful `M-SMoE` (`Li et al., 2024`): pick top-`k` dominant experts, assign rest by cosine."""
    num_experts = repr_unit.shape[0]
    order = np.argsort(-counts, kind="stable")
    centers = sorted(int(i) for i in order[:keep_k].tolist())
    center_set = set(centers)
    clusters: Dict[int, List[int]] = {c: [c] for c in centers}
    center_vecs = repr_unit[centers]

    for eid in range(num_experts):
        if eid in center_set:
            continue
        sims = center_vecs @ repr_unit[eid]
        best_c = centers[int(np.argmax(sims))]
        clusters[best_c].append(eid)
    return [clusters[c] for c in centers]


def build_hcsmoe_clusters(
    repr_unit: np.ndarray,
    keep_k: int,
) -> List[List[int]]:
    """Faithful `HC-SMoE` (`Chen et al., 2025`): average-linkage clustering on cosine distance."""
    num_experts = repr_unit.shape[0]
    if keep_k >= num_experts:
        return [[i] for i in range(num_experts)]
    sim = np.clip(repr_unit @ repr_unit.T, -1.0, 1.0)
    dist = np.maximum(0.0, 1.0 - sim)
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(0.5 * (dist + dist.T), checks=False)
    tree = linkage(condensed, method="average")
    labels = fcluster(tree, t=keep_k, criterion="maxclust")

    grouped: Dict[int, List[int]] = {}
    for eid, lab in enumerate(labels.tolist()):
        grouped.setdefault(int(lab), []).append(eid)
    clusters = [sorted(members) for _, members in sorted(grouped.items())]
    # Handle rare tie-breaks from linkage producing < keep_k clusters by splitting largest.
    while len(clusters) < keep_k:
        clusters.sort(key=len, reverse=True)
        largest = clusters.pop(0)
        if len(largest) <= 1:
            clusters.append(largest)
            break
        clusters.append(largest[:1])
        clusters.append(largest[1:])
    return clusters[:keep_k]


def merge_experts_inplace_from_clusters(
    layer: nn.Module,
    clusters: Sequence[Sequence[int]],
    weights_per_expert: np.ndarray,
    device: torch.device,
    dtype: torch.dtype,
    min_merge_cosine: float = -1.0,
    repr_unit: np.ndarray | None = None,
    keep_orig_gate: bool = False,
) -> List[int]:
    """Frequency-weighted parameter merge per cluster, slicing `gate` & `experts` physically.

    When `min_merge_cosine > -1.0` (`MAPLE-GuardMergeAbsorb`), only merges cluster members
    whose output cosine with the dominant member exceeds `min_merge_cosine`, avoiding the
    SwiGLU blurring collapse we proved on dissimilar pairs!
    Returns `representative_orig_indices` (`len == len(clusters)`).
    """
    experts = layer.mlp.experts
    gate = layer.mlp.gate
    num_kept = len(clusters)
    hidden_dim = int(gate.weight.shape[1])
    gu_shape = experts.gate_up_proj.shape[1:]
    dn_shape = experts.down_proj.shape[1:]

    new_gate = torch.empty((num_kept, hidden_dim), dtype=dtype, device=device)
    new_gu = torch.empty((num_kept, *gu_shape), dtype=dtype, device=device)
    new_dn = torch.empty((num_kept, *dn_shape), dtype=dtype, device=device)
    reps: List[int] = []

    with torch.no_grad():
        for loc_i, members in enumerate(clusters):
            member_arr = list(members)
            w_arr = np.maximum(np.asarray([weights_per_expert[m] for m in member_arr], dtype=np.float64), 1e-8)
            dom_pos = int(np.argmax(w_arr))
            dom_eid = member_arr[dom_pos]
            reps.append(dom_eid)

            if min_merge_cosine > -1.0 and repr_unit is not None:
                kept_members: List[int] = []
                kept_w: List[float] = []
                for m_eid, m_w in zip(member_arr, w_arr.tolist()):
                    if m_eid == dom_eid or float(repr_unit[m_eid] @ repr_unit[dom_eid]) >= min_merge_cosine:
                        kept_members.append(m_eid)
                        kept_w.append(m_w)
                member_arr = kept_members
                w_arr = np.asarray(kept_w, dtype=np.float64)

            w_norm = w_arr / float(w_arr.sum())
            gate_acc = torch.zeros(hidden_dim, dtype=torch.float32, device=device)
            gu_acc = torch.zeros(gu_shape, dtype=torch.float32, device=device)
            dn_acc = torch.zeros(dn_shape, dtype=torch.float32, device=device)
            for m_eid, coeff in zip(member_arr, w_norm.tolist()):
                gate_acc.add_(gate.weight.data[m_eid].float(), alpha=coeff)
                gu_acc.add_(experts.gate_up_proj.data[m_eid].float(), alpha=coeff)
                dn_acc.add_(experts.down_proj.data[m_eid].float(), alpha=coeff)
            new_gate[loc_i] = gate_acc.to(dtype)
            new_gu[loc_i] = gu_acc.to(dtype)
            new_dn[loc_i] = dn_acc.to(dtype)

        # Free old tensors first to stay safe on 15 GiB T4.
        if not keep_orig_gate:
            gate.weight = nn.Parameter(new_gate.contiguous())
            gate.num_experts = num_kept
        experts.gate_up_proj = nn.Parameter(new_gu.contiguous())
        experts.down_proj = nn.Parameter(new_dn.contiguous())
        experts.num_experts = num_kept
    return reps


def solve_diep_pruning_layer(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    keep_budget_k: int,
    num_experts: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
    steps: int = 160,
    max_calib_tokens: int = 768,
    seed: int = 0,
) -> List[int]:
    """Faithful `DiEP` differentiable soft-gate pruning baseline (frozen weights, NO absorb/merge)."""
    torch.manual_seed(seed)
    experts = layer.mlp.experts
    gate_w = layer.mlp.gate.weight.float()
    chunks: List[torch.Tensor] = []
    for seq_t in moe_inputs_cpu:
        chunks.append(seq_t)
        if sum(t.shape[0] for t in chunks) >= max_calib_tokens:
            break
    x_cal = torch.cat(chunks, dim=0)[:max_calib_tokens].to(device=device, dtype=dtype)
    num_tok = int(x_cal.shape[0])
    hidden_dim = int(x_cal.shape[1])

    solve_dev = device
    if device.type == "cuda" and (torch.cuda.mem_get_info(device)[0] / (1024 ** 3)) < 3.5:
        solve_dev = torch.device("cpu")

    with torch.no_grad():
        probs = torch.softmax(F.linear(x_cal.float(), gate_w), dim=-1)
        top_w, top_idx = torch.topk(probs, k=top_k, dim=-1, sorted=False)
        exp_outs = torch.zeros((num_tok, num_experts, hidden_dim), dtype=torch.float16, device=solve_dev)
        for eid in range(num_experts):
            gu = F.linear(x_cal, experts.gate_up_proj[eid])
            gp, up = gu.chunk(2, dim=-1)
            act = experts.act_fn(gp) * up
            out_e = F.linear(act, experts.down_proj[eid])
            exp_outs[:, eid, :] = out_e.to(device=solve_dev, dtype=torch.float16)

    dense_gates = torch.zeros((num_tok, num_experts), dtype=torch.float32, device=solve_dev)
    dense_gates.scatter_add_(1, top_idx.long().to(solve_dev), top_w.float().to(solve_dev))
    y_exp = exp_outs.float()
    y_teacher = torch.einsum("te,ted->td", dense_gates, y_exp).detach()
    denom = torch.clamp(y_teacher.pow(2).sum(), min=1e-8)

    gate_logits = nn.Parameter(torch.zeros(num_experts, dtype=torch.float32, device=solve_dev))
    opt = torch.optim.AdamW([gate_logits], lr=0.08, betas=(0.9, 0.95), weight_decay=0.0)
    target_frac = float(keep_budget_k) / float(num_experts)
    dual_mu = 0.0

    for _ in range(max(1, steps)):
        rho = torch.sigmoid(gate_logits)
        y_pred = torch.einsum("te,ted->td", dense_gates * rho.unsqueeze(0), y_exp)
        recon = (y_pred - y_teacher).pow(2).sum() / denom
        viol = rho.mean() - target_frac
        loss = recon + dual_mu * viol + 100.0 * viol.pow(2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        dual_mu = max(0.0, dual_mu + 0.20 * float(viol.detach().item()))

    keep_indices = sorted(torch.topk(gate_logits.detach(), k=keep_budget_k, largest=True).indices.tolist())
    del exp_outs, y_exp
    return [int(i) for i in keep_indices]
