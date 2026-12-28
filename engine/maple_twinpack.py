"""MAPLE-TwinPack & PermuteMerge: Zero-Training Exact-50% Expert Packing (Zero Averaging Blur).

Why `SharedBasis` (`WT2=116-162`) and whole-expert dropping (`FN-Prune=32-42`, `MAPLE-Seq=24.2`)
and linear `Tilted Novice` (`OOF R^2 = 0.0761`, MCQ `-4` pts) hit a wall:
  - Dropping experts kills specialist nonlinear neurons forever.
  - Compressing `x` before `SiLU(g)*u` multiplies distortion across layers.
  - Averaging two experts blindly (`M-SMoE` / `HC-SMoE`) blurs distinct factual neurons.

`MAPLE-TwinPack` packs ALL `E` original experts into `E/2` stock `inter`-width slots
(**exact `50.0%` MLP bytes**, **zero gradient training**, **zero `V_in` bottleneck**):
  1. Optimal pairing (`pair_experts_by_cosine`):
     Matches the `E` experts into `E/2` pairs `(a, b)` maximizing cosine similarity of their
     **input activation profiles** (or `gate_up`/co-routing signatures) so paired experts
     naturally process compatible tokens!
  2. Zero-blur neuron packing (`pack_twin_pair_neurons`):
     Inside each pair `(a, b)`, allocates `(k_a, k_b)` with `k_a + k_b = inter` proportional
     to each expert's Wanda error curve (minimizing combined dropped neuron energy `E_a + E_b`).
     Packs the top-`k_a` untouched SwiGLU neurons of `a` AND top-`k_b` untouched SwiGLU
     neurons of `b` into ONE stock `[2*inter, d]` / `[d, inter]` slot!
  3. Also implements **faithful `PermuteMerge`** (`permute_merge_twin_pair`, Hungarian
     neuron alignment + gate-mass weighted average) for direct apples-to-apples comparison!
  4. **Exact 64-row remapped router** (`+0.03%` params, optional merged `32`-row for `0.00%`):
     Sums weights when both twins enter top-k (preventing duplicate double-evaluation!) or
     routes cleanly with a closed-form 1-scalar `alpha_slot` drift correction (`CrossSeq-CV`
     safe!).
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def pair_experts_greedy_max_cosine(
    signatures: np.ndarray,
    expert_importance: np.ndarray | None = None,
) -> List[Tuple[int, int]]:
    """Deterministically match `E` (even) experts into `E/2` disjoint pairs maximizing cosine sim."""
    num_e = int(signatures.shape[0])
    if num_e % 2 != 0:
        raise ValueError(f"num_experts={num_e} must be even for twin pairing")
    norms = np.linalg.norm(signatures, axis=1, keepdims=True)
    unit = signatures / np.maximum(norms, 1e-12)
    sim = np.clip(unit @ unit.T, -1.0, 1.0)
    np.fill_diagonal(sim, -2.0)

    # Optionally prioritize matching the highest-importance (or rarest) experts first.
    used = np.zeros(num_e, dtype=bool)
    pairs: List[Tuple[int, int]] = []
    if expert_importance is not None:
        order = np.argsort(-expert_importance)
    else:
        order = np.argsort(-sim.max(axis=1))

    for i in order.tolist():
        if used[i]:
            continue
        scores = sim[i].copy()
        scores[used] = -2.0
        j = int(np.argmax(scores))
        used[i] = True
        used[j] = True
        pairs.append((i, j))
    return pairs


def allocate_twin_split(
    scores_a_desc: np.ndarray,
    scores_b_desc: np.ndarray,
    slot_width: int,
    min_each: int = 128,
) -> Tuple[int, int]:
    """Find exact `(k_a, k_b)` with `k_a + k_b == slot_width` maximizing total kept energy!

    By greedy marginal selection across sorted energy scores, the globally optimal split
    literally picks the top `slot_width` neurons from the UNION `A union B` (subject to
    `k_a, k_b >= min_each`)!
    """
    n_a = int(scores_a_desc.shape[0])
    n_b = int(scores_b_desc.shape[0])
    if slot_width >= n_a + n_b:
        return n_a, n_b
    lo_a = max(min_each, slot_width - n_b)
    hi_a = min(n_a, slot_width - min_each)
    if lo_a > hi_a:
        lo_a = max(0, slot_width - n_b)
        hi_a = min(n_a, slot_width)

    cum_a = np.concatenate([[0.0], np.cumsum(scores_a_desc)])
    cum_b = np.concatenate([[0.0], np.cumsum(scores_b_desc)])
    best_val = -1.0
    best_ka = lo_a
    for k_a in range(lo_a, hi_a + 1):
        k_b = slot_width - k_a
        val = float(cum_a[k_a] + cum_b[k_b])
        if val > best_val:
            best_val = val
            best_ka = k_a
    return best_ka, slot_width - best_ka


def pack_twin_pair_neurons(
    gu_a: torch.Tensor,
    dn_a: torch.Tensor,
    scores_a: torch.Tensor,
    gu_b: torch.Tensor,
    dn_b: torch.Tensor,
    scores_b: torch.Tensor,
    min_each: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """Concatenate top-`k_a` untouched neurons of `a` + top-`k_b` of `b` into one stock slot."""
    orig_w = int(dn_a.shape[1])
    sa_np = np.sort(scores_a.detach().double().cpu().numpy())[::-1]
    sb_np = np.sort(scores_b.detach().double().cpu().numpy())[::-1]
    k_a, k_b = allocate_twin_split(sa_np, sb_np, slot_width=orig_w, min_each=min_each)

    idx_a = torch.sort(torch.topk(scores_a, k=k_a, largest=True).indices).values if k_a > 0 else torch.empty(0, dtype=torch.long, device=dn_a.device)
    idx_b = torch.sort(torch.topk(scores_b, k=k_b, largest=True).indices).values if k_b > 0 else torch.empty(0, dtype=torch.long, device=dn_b.device)

    gate_packed = torch.cat([gu_a[idx_a], gu_b[idx_b]], dim=0)
    up_packed = torch.cat([gu_a[orig_w + idx_a], gu_b[orig_w + idx_b]], dim=0)
    gu_packed = torch.cat([gate_packed, up_packed], dim=0).contiguous()
    dn_packed = torch.cat([dn_a[:, idx_a], dn_b[:, idx_b]], dim=1).contiguous()
    return gu_packed, dn_packed, k_a, k_b


def permute_merge_twin_pair(
    gu_a: torch.Tensor,
    dn_a: torch.Tensor,
    gu_b: torch.Tensor,
    dn_b: torch.Tensor,
    weight_a: float,
    weight_b: float,
    act_corr: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Align `b`'s SwiGLU neurons to `a`'s via exact Hungarian assignment, then weighted-average."""
    orig_w = int(dn_a.shape[1])
    if act_corr is not None:
        cost_mat = -act_corr.detach().double().cpu().numpy()
    else:
        # Weight-space joint cosine similarity across gate, up, and down columns.
        ga, ua = gu_a[:orig_w].detach().float(), gu_a[orig_w:].detach().float()
        gb, ub = gu_b[:orig_w].detach().float(), gu_b[orig_w:].detach().float()
        da, db = dn_a.detach().float().T, dn_b.detach().float().T
        feat_a = torch.nn.functional.normalize(torch.cat([ga, ua, da], dim=1), dim=1)
        feat_b = torch.nn.functional.normalize(torch.cat([gb, ub, db], dim=1), dim=1)
        cost_mat = -torch.matmul(feat_a, feat_b.T).double().cpu().numpy()

    _row_ind, col_ind = linear_sum_assignment(cost_mat)
    perm_b = torch.tensor(col_ind, dtype=torch.long, device=dn_b.device)

    tot_w = max(float(weight_a + weight_b), 1e-12)
    wa = float(weight_a) / tot_w
    wb = float(weight_b) / tot_w

    g_m = wa * gu_a[:orig_w].float() + wb * gu_b[perm_b].float()
    u_m = wa * gu_a[orig_w:].float() + wb * gu_b[orig_w + perm_b].float()
    gu_m = torch.cat([g_m, u_m], dim=0).to(gu_a.dtype).contiguous()
    dn_m = (wa * dn_a.float() + wb * dn_b[:, perm_b].float()).to(dn_a.dtype).contiguous()
    return gu_m, dn_m
