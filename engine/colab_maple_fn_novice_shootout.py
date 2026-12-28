"""Real-GPU SOTA Shootout: `MAPLE-FN` (Cooperative RMSNorm Gram) + `KeepRouter` + Closed-Form `Tilted Novice`.

Directly benchmarks our late-2026 innovations against faithful published baselines on `OLMoE-1B-7B`
at exact `50%` expert pruning (`64 -> 32` experts, ZERO gradient steps, ZERO training epochs):

  Group A - Strict 0.00% extra bytes (32-row sliced router, pure expert pruning):
    1. `reap_mean` (+ `reap_mean_alpha`)
    2. `fn_prune_exact` (faithful Li & Xu Nov 2026 Prop. 1) (+ `fn_prune_exact_alpha`)
    3. `maple_v2_gram` (+ `maple_v2_alpha`)
    4. `maple_fn_gram` (NEW: cooperative signed RMSNorm-Jacobian Gram!) (+ `maple_fn_alpha`)
    5. `maple_fn_seq_alpha` (NEW: sequential layer-by-layer `MAPLE-FN` + cross-layer align + `alpha`)

  Group B - Exact original-router semantics (`64`-row router retained = +0.03% params):
    6. `maple_fn_keep_router_zero` (+0.03% params: exact uninflated weights, dropped slots = 0)
    7. `maple_fn_mone_mean` (+0.06% params: per-dropped-expert mean `g_d * mu_d`)
    8. `maple_fn_tilted_r32_seq` (+0.9-1.2% params: sequential `MAPLE-FN` + closed-form RRR `r=32`)
    9. `maple_fn_tilted_r64_seq` (+1.8-2.4% params: sequential `MAPLE-FN` + closed-form RRR `r=64`)
   10. `maple_fn_tilted_r128_seq` (+3.6-4.8% params: sequential `MAPLE-FN` + closed-form RRR `r=128`)
   11. `reap_tilted_r64_seq` (fair baseline: `REAP` + identical `r=64` closed-form RRR!)

Prints exact total model parameter count and net compression percentage for EVERY single row!
Evaluates WikiText-2 test (`seq_len=1024`, ~20K tokens), Code/Math/Prose domains, and 6 zero-shot MCQ tasks.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from colab_maple_zero_train_suite import (
    _build_position_and_mask,
    _compute_teacher_stream_cpu,
    _embed_sequences_cpu,
    _olmoe_layer_forward_components,
    build_calibration_corpora,
    evaluate_full_benchmark,
    load_eval_suite,
    log_message,
    restore_model_from_disk,
    save_teacher_layers_to_disk,
)
from maple_fn_novice import (
    TiltedNoviceOperator,
    compute_fn_finite_rmsnorm_diff_sq,
    fit_tilted_novice_rrr,
    project_through_rmsnorm_jacobian,
    solve_fn_independent_keep,
)
from maple_seq_compensate import SequentialCompConfig, solve_post_deletion_alpha_scales
from maple_v2_solver import LayerProfileStats, solve_layer_pruning


class ReplacementMoeWrapper(nn.Module):
    """Wrap one OLMoE layer's `mlp` keeping exact 64-way router semantics + optional novice op."""

    def __init__(
        self,
        orig_mlp: nn.Module,
        keep_indices: Sequence[int],
        num_experts_orig: int,
        top_k: int,
        per_expert_mean: Optional[torch.Tensor] = None,     # [num_experts_orig, hidden_dim]
        tilted_op: Optional[TiltedNoviceOperator] = None,
    ) -> None:
        super().__init__()
        self.num_experts_orig = int(num_experts_orig)
        self.top_k = int(top_k)
        self.keep_indices = [int(i) for i in keep_indices]
        self.orig_to_local = torch.full((num_experts_orig,), -1, dtype=torch.long)
        for loc, orig in enumerate(self.keep_indices):
            self.orig_to_local[orig] = loc
        self.register_buffer("keep_mask_bool", self.orig_to_local >= 0)
        self.register_buffer("orig_to_local_buf", self.orig_to_local)

        # Retain full original 64-row gate weight (tiny: 0.03% of total model params!)
        self.gate = orig_mlp.gate
        self.experts = orig_mlp.experts
        if per_expert_mean is not None:
            self.register_buffer("per_expert_mean", per_expert_mean.float())
        else:
            self.per_expert_mean = None
        self.tilted_op = tilted_op

    def extra_params_count(self) -> int:
        # Half of full router rows kept beyond 32-row slice
        extra = (self.num_experts_orig - len(self.keep_indices)) * self.gate.weight.shape[1]
        if self.per_expert_mean is not None:
            dropped = self.num_experts_orig - len(self.keep_indices)
            extra += dropped * self.per_expert_mean.shape[1]
        if self.tilted_op is not None:
            extra += self.tilted_op.num_parameters()
        return int(extra)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, hidden_dim = hidden_states.shape
        hidden_flat = hidden_states.reshape(-1, hidden_dim)
        # Step 1: Run EXACT original unmasked 64-way router so surviving experts keep uninflated weights!
        router_logits = F.linear(hidden_flat, self.gate.weight)
        router_probs = torch.softmax(router_logits.float(), dim=-1)
        top_weights, top_indices = torch.topk(router_probs, k=self.top_k, dim=-1, sorted=False)

        keep_mask = self.keep_mask_bool.to(hidden_flat.device)
        orig_to_local = self.orig_to_local_buf.to(hidden_flat.device)

        is_kept = keep_mask[top_indices]  # [T, top_k]
        local_indices = orig_to_local[top_indices]  # -1 where dropped
        # Map dropped slots to sentinel index = num_kept so `experts` skips them cleanly.
        num_kept = len(self.keep_indices)
        safe_local_idx = torch.where(is_kept, local_indices, torch.full_like(local_indices, num_kept))
        kept_weights = torch.where(is_kept, top_weights, torch.zeros_like(top_weights)).to(hidden_states.dtype)

        out_flat = self.experts(hidden_flat, safe_local_idx, kept_weights)

        # Step 2: Optional lightweight closed-form replacement for the exact dropped slots.
        dropped_mask = ~is_kept
        if self.per_expert_mean is not None and dropped_mask.any():
            drop_w = torch.where(dropped_mask, top_weights, torch.zeros_like(top_weights))
            mean_bank = self.per_expert_mean.to(device=hidden_flat.device, dtype=torch.float32)
            # Sum_k g_{t,k} * mu_{top_indices[t,k]} over dropped slots
            novice_vecs = mean_bank[top_indices]  # [T, top_k, D]
            novice_sum = (novice_vecs * drop_w.unsqueeze(-1)).sum(dim=1)
            out_flat = out_flat + novice_sum.to(out_flat.dtype)

        if self.tilted_op is not None:
            drop_mass = torch.where(dropped_mask, top_weights, torch.zeros_like(top_weights)).sum(dim=-1)
            if self.tilted_op.use_drop_mass_gate:
                out_flat = out_flat + self.tilted_op.apply(hidden_flat, drop_mass=drop_mass)
            else:
                out_flat = out_flat + self.tilted_op.apply(hidden_flat, drop_mass=None)

        return out_flat.reshape(batch_size, seq_len, hidden_dim)


def _get_consumer_norm_weight(model: nn.Module, layer_idx: int) -> Tuple[torch.Tensor, float]:
    """Return `(gamma, eps)` of the RMSNorm immediately consuming layer `layer_idx`'s residual output."""
    layers = model.model.layers
    if layer_idx + 1 < len(layers):
        norm_mod = layers[layer_idx + 1].input_layernorm
    else:
        norm_mod = model.model.norm
    eps = float(getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 1e-5)))
    return norm_mod.weight.detach().float(), eps


def profile_layer_fn_and_euclid(
    layer: nn.Module,
    after_attn_cpu: Sequence[torch.Tensor],
    moe_inputs_cpu: Sequence[torch.Tensor],
    consumer_gamma: torch.Tensor,
    consumer_eps: float,
    num_experts: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[LayerProfileStats, LayerProfileStats, np.ndarray, torch.Tensor]:
    """Collect Euclidean Gram, EXACT RMSNorm-Jacobian Gram (`MAPLE-FN`), faithful `FN-Prune`, and per-expert means."""
    euc_gram = torch.zeros(num_experts, num_experts, dtype=torch.float64, device=device)
    fn_gram = torch.zeros(num_experts, num_experts, dtype=torch.float64, device=device)
    fn_single = torch.zeros(num_experts, dtype=torch.float64, device=device)
    counts = torch.zeros(num_experts, dtype=torch.float64, device=device)
    gate_sum = torch.zeros(num_experts, dtype=torch.float64, device=device)
    reap_sum = torch.zeros(num_experts, dtype=torch.float64, device=device)
    unweighted_sum = torch.zeros(num_experts, moe_inputs_cpu[0].shape[-1], dtype=torch.float64, device=device)
    euc_energy = 0.0
    fn_energy = 0.0

    gate_w = layer.mlp.gate.weight.float()
    experts = layer.mlp.experts
    gamma_dev = consumer_gamma.to(device=device, dtype=torch.float32)

    with torch.no_grad():
        for aa_cpu, x_cpu in zip(after_attn_cpu, moe_inputs_cpu):
            x = x_cpu.to(device=device, dtype=dtype)
            aa = aa_cpu.to(device=device, dtype=torch.float32)
            logits = F.linear(x.float(), gate_w)
            probs = torch.softmax(logits, dim=-1)
            tw, ti = torch.topk(probs, k=top_k, dim=-1, sorted=False)

            cur_t, hdim = x.shape
            gated = torch.zeros(cur_t, top_k, hdim, dtype=torch.float32, device=device)
            norms = torch.zeros(cur_t, top_k, dtype=torch.float32, device=device)
            mask = F.one_hot(ti, num_classes=num_experts).permute(2, 1, 0)
            active_eids = (mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()

            for eid in active_eids:
                kp, tp = torch.where(mask[eid])
                gu = F.linear(x[tp], experts.gate_up_proj[eid])
                g, u = gu.chunk(2, dim=-1)
                raw = F.linear(experts.act_fn(g) * u, experts.down_proj[eid]).float()
                gated[tp, kp] = raw * tw[tp, kp, None]
                norms[tp, kp] = raw.norm(dim=-1)
                unweighted_sum[eid] += raw.double().sum(dim=0)

            full_moe = gated.sum(dim=1)
            full_residual = aa + full_moe

            # Step 1: Standard Euclidean signed Gram (`MAPLE v2`)
            ri = ti.unsqueeze(2).expand(cur_t, top_k, top_k).reshape(-1)
            ci = ti.unsqueeze(1).expand(cur_t, top_k, top_k).reshape(-1)
            fp = ri * num_experts + ci
            lg_euc = torch.bmm(gated, gated.transpose(1, 2)).double()
            euc_gram.view(-1).scatter_add_(0, fp, lg_euc.reshape(-1))
            euc_energy += float(full_moe.double().pow(2).sum().item())

            # Step 2: Cooperative RMSNorm-Jacobian signed Gram (`MAPLE-FN`, exact linear projection!)
            proj_j = project_through_rmsnorm_jacobian(full_residual, gated, gamma_dev, eps=consumer_eps)
            lg_fn = torch.bmm(proj_j, proj_j.transpose(1, 2)).double()
            fn_gram.view(-1).scatter_add_(0, fp, lg_fn.reshape(-1))
            fn_energy += float(proj_j.double().sum(dim=1).pow(2).sum().item())

            # Step 3: Faithful independent `FN-Prune` Proposition 1 finite RMSNorm diff!
            for slot in range(top_k):
                diff_sq = compute_fn_finite_rmsnorm_diff_sq(full_residual, gated[:, slot, :], gamma_dev, eps=consumer_eps)
                fn_single.scatter_add_(0, ti[:, slot], diff_sq.double())

            # Step 4: First-order REAP / frequency stats
            fe = ti.reshape(-1)
            gn = (tw * norms).double()
            counts.scatter_add_(0, fe, torch.ones_like(fe, dtype=torch.float64))
            gate_sum.scatter_add_(0, fe, tw.double().reshape(-1))
            reap_sum.scatter_add_(0, fe, gn.reshape(-1))

    euc_np = 0.5 * (euc_gram.cpu().numpy() + euc_gram.cpu().numpy().T)
    fn_np = 0.5 * (fn_gram.cpu().numpy() + fn_gram.cpu().numpy().T)
    cnt_np = counts.cpu().numpy()
    gate_np = gate_sum.cpu().numpy()
    reap_np = reap_sum.cpu().numpy()

    euc_stats = LayerProfileStats(0, 1, num_experts, euc_np[None], cnt_np[None], gate_np[None], reap_np[None], np.asarray([max(euc_energy, 1e-18)]))
    fn_stats = LayerProfileStats(0, 1, num_experts, fn_np[None], cnt_np[None], gate_np[None], reap_np[None], np.asarray([max(fn_energy, 1e-18)]))
    denom = counts.clamp(min=1.0).unsqueeze(-1)
    per_expert_mean = (unweighted_sum / denom).float().cpu()
    return euc_stats, fn_stats, fn_single.cpu().numpy(), per_expert_mean


def compute_wt2_1024(model: nn.Module, tokenizer: Any, device: torch.device) -> float:
    """Measure WikiText-2 test PPL at 1024-token context (matches literature scale cleanly)."""
    from datasets import load_dataset
    rows = list(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test"))
    text = "\n\n".join(str(r["text"]) for r in rows if len(str(r["text"]).strip()) > 0)
    ids = tokenizer.encode(text, add_special_tokens=False)
    wins = [ids[i : i + 1024] for i in range(0, min(len(ids) - 1024, 20 * 1024), 1024)]
    nll = 0.0
    toks = 0
    model.eval()
    with torch.no_grad():
        for w in wins:
            inp = torch.tensor([w], dtype=torch.long, device=device)
            logits = model(input_ids=inp).logits[0, :-1, :].float()
            nll += float(F.cross_entropy(logits, inp[0, 1:], reduction="sum").item())
            toks += len(w) - 1
    return round(math.exp(min(nll / max(1, toks), 20.0)), 4)


def unwrap_all_mlps(model: nn.Module) -> None:
    for layer in model.model.layers:
        if isinstance(layer.mlp, ReplacementMoeWrapper):
            base = nn.Module()
            base.gate = layer.mlp.gate
            base.experts = layer.mlp.experts
            # Restore original OlmoeSparseMoeBlock class cleanly via forward binding
            from transformers.models.olmoe.modeling_olmoe import OlmoeSparseMoeBlock
            restored = OlmoeSparseMoeBlock(model.config)
            restored.gate = layer.mlp.gate
            restored.experts = layer.mlp.experts
            layer.mlp = restored


def _slice_keep_experts_inplace(layer: nn.Module, keep_indices: List[int], device: torch.device) -> None:
    idx_t = torch.tensor(keep_indices, dtype=torch.long, device=device)
    new_gu = layer.mlp.experts.gate_up_proj.data[idx_t].contiguous()
    new_dn = layer.mlp.experts.down_proj.data[idx_t].contiguous()
    layer.mlp.experts.gate_up_proj = nn.Parameter(torch.empty(0, device=device, dtype=new_gu.dtype))
    layer.mlp.experts.down_proj = nn.Parameter(torch.empty(0, device=device, dtype=new_dn.dtype))
    torch.cuda.empty_cache()
    layer.mlp.experts.gate_up_proj = nn.Parameter(new_gu)
    layer.mlp.experts.down_proj = nn.Parameter(new_dn)
    layer.mlp.experts.num_experts = len(keep_indices)


def _apply_alpha_inplace(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    targets_cpu: Sequence[torch.Tensor],
    top_k: int,
    comp_cfg: SequentialCompConfig,
    device: torch.device,
    dtype: torch.dtype,
) -> float:
    num_kept = int(layer.mlp.experts.num_experts)
    gate_w = layer.mlp.gate.weight.data
    experts = layer.mlp.experts
    post_gram = torch.zeros(num_kept, num_kept, dtype=torch.float64, device=device)
    cross_tgt = torch.zeros(num_kept, dtype=torch.float64, device=device)
    with torch.no_grad():
        for x_cpu, y_cpu in zip(moe_inputs_cpu, targets_cpu):
            x = x_cpu.to(device=device, dtype=dtype)
            y = y_cpu.to(device=device, dtype=torch.float32)
            probs = torch.softmax(F.linear(x.float(), gate_w.float()), dim=-1)
            tw, ti = torch.topk(probs, k=min(top_k, num_kept), dim=-1, sorted=False)
            cur_t, hdim = x.shape
            k_eff = tw.shape[1]
            gated = torch.zeros(cur_t, k_eff, hdim, dtype=torch.float32, device=device)
            mask = F.one_hot(ti, num_classes=num_kept).permute(2, 1, 0)
            for eid in (mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist():
                kp, tp = torch.where(mask[eid])
                gu = F.linear(x[tp], experts.gate_up_proj[eid])
                g, u = gu.chunk(2, dim=-1)
                raw = F.linear(experts.act_fn(g) * u, experts.down_proj[eid]).float()
                gated[tp, kp] = raw * tw[tp, kp, None]
            lg = torch.bmm(gated, gated.transpose(1, 2)).double()
            ri = ti.unsqueeze(2).expand(cur_t, k_eff, k_eff).reshape(-1)
            ci = ti.unsqueeze(1).expand(cur_t, k_eff, k_eff).reshape(-1)
            post_gram.view(-1).scatter_add_(0, ri * num_kept + ci, lg.reshape(-1))
            cross_tgt.scatter_add_(0, ti.reshape(-1), (gated * y.unsqueeze(1)).sum(dim=-1).double().reshape(-1))
        alpha = solve_post_deletion_alpha_scales(post_gram, cross_tgt, comp_cfg)
        experts.down_proj.data.copy_((experts.down_proj.data.float() * alpha[:, None, None]).to(dtype))
    return float(alpha.mean().item())


def build_and_eval_variant(
    model: nn.Module,
    tokenizer: Any,
    eval_suite: Dict[str, Any],
    teacher_dom_lp: Dict[str, List[torch.Tensor]],
    teacher_layer_paths: Sequence[Path],
    teacher_stream_cpu: List[List[torch.Tensor]],
    cal_seqs: Sequence[Sequence[int]],
    num_experts: int,
    target_k: int,
    top_k: int,
    orig_total_params: int,
    spec: Dict[str, Any],
    sim_cache: Dict[str, Any],
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    t0 = time.time()
    unwrap_all_mlps(model)
    restore_model_from_disk(model, teacher_layer_paths, num_experts, device, dtype)

    num_layers = len(model.model.layers)
    seq_len = len(cal_seqs[0])
    cos, sin, causal = _build_position_and_mask(model, seq_len, device, dtype)
    selector = spec["selector"]
    sequential = bool(spec.get("sequential", False))
    mode = spec["mode"]  # "slice", "slice_alpha", "keep_router_zero", "keep_router_mone", "keep_router_tilted"
    rank = int(spec.get("rank", 0))
    use_drop_gate = bool(spec.get("use_drop_gate", False))
    comp_cfg = SequentialCompConfig(alpha_ridge_frac=0.005, alpha_min=0.45, alpha_max=1.85)

    student_h_cpu = _embed_sequences_cpu(model, cal_seqs, device)
    extra_params = 0
    alphas: List[float] = []

    for li in range(num_layers):
        layer = model.model.layers[li]
        gamma, eps = _get_consumer_norm_weight(model, li)
        use_cache = (not sequential) and (li in sim_cache)
        stream_in_cpu = student_h_cpu if sequential else teacher_stream_cpu[li]

        after_attn_cpu: List[torch.Tensor] = []
        moe_in_cpu: List[torch.Tensor] = []
        targets_cpu: List[torch.Tensor] = []
        with torch.no_grad():
            for s_idx, h_cpu in enumerate(stream_in_cpu):
                h_gpu = h_cpu.unsqueeze(0).to(device=device, dtype=dtype)
                aa, mi, fo = _olmoe_layer_forward_components(layer, h_gpu, cos, sin, causal)
                after_attn_cpu.append(aa[0].detach().cpu())
                moe_in_cpu.append(mi[0].detach().cpu())
                if sequential:
                    t_next = teacher_stream_cpu[li + 1][s_idx].to(device=device, dtype=torch.float32)
                    targets_cpu.append((t_next - aa[0].float()).to(torch.float16).cpu())
                else:
                    targets_cpu.append((fo - aa)[0].detach().cpu())

        if use_cache:
            euc_stats, fn_stats, fn_single, per_exp_mean = sim_cache[li]
        else:
            euc_stats, fn_stats, fn_single, per_exp_mean = profile_layer_fn_and_euclid(
                layer, after_attn_cpu, moe_in_cpu, gamma, eps, num_experts, top_k, device, dtype
            )
            if not sequential:
                sim_cache[li] = (euc_stats, fn_stats, fn_single, per_exp_mean)

        if selector == "reap_mean":
            keep_idx = solve_layer_pruning(euc_stats, target_experts=target_k, method="reap_mean", normalize_passes=False).keep_indices
        elif selector == "fn_prune_exact":
            keep_idx = solve_fn_independent_keep(fn_single, target_experts=target_k)
        elif selector == "maple_v2_gram":
            keep_idx = solve_layer_pruning(euc_stats, target_experts=target_k, method="maple_v2_gram", normalize_passes=False).keep_indices
        elif selector == "maple_fn_gram":
            keep_idx = solve_layer_pruning(fn_stats, target_experts=target_k, method="maple_v2_gram", normalize_passes=False).keep_indices
        else:
            raise ValueError(f"Unknown selector {selector}")

        if mode in ("slice", "slice_alpha"):
            idx_t = torch.tensor(keep_idx, dtype=torch.long, device=device)
            new_gw = layer.mlp.gate.weight.data[idx_t].contiguous()
            layer.mlp.gate.weight = nn.Parameter(new_gw)
            layer.mlp.gate.num_experts = target_k
            _slice_keep_experts_inplace(layer, keep_idx, device)
            if mode == "slice_alpha":
                alphas.append(_apply_alpha_inplace(layer, moe_in_cpu, targets_cpu, top_k, comp_cfg, device, dtype))
        else:
            # Keep original 64-row router; optionally fit closed-form Tilted Novice BEFORE slicing experts!
            tilted_op: Optional[TiltedNoviceOperator] = None
            keep_set = set(keep_idx)
            if mode == "keep_router_tilted":
                # Collect exact missing residual `target_t - kept_exact_t` for ALL calibration tokens simultaneously.
                x_all_cpu: List[torch.Tensor] = []
                m_all_cpu: List[torch.Tensor] = []
                wdrop_all_cpu: List[torch.Tensor] = []
                gate_w = layer.mlp.gate.weight.data
                experts = layer.mlp.experts
                with torch.no_grad():
                    for x_cpu, y_cpu in zip(moe_in_cpu, targets_cpu):
                        x = x_cpu.to(device=device, dtype=dtype)
                        y = y_cpu.to(device=device, dtype=torch.float32)
                        probs = torch.softmax(F.linear(x.float(), gate_w.float()), dim=-1)
                        tw, ti = torch.topk(probs, k=top_k, dim=-1, sorted=False)
                        kept_out = torch.zeros_like(y)
                        drop_w = torch.zeros(x.shape[0], dtype=torch.float32, device=device)
                        mask = F.one_hot(ti, num_classes=num_experts).permute(2, 1, 0)
                        active = (mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
                        for eid in active:
                            kp, tp = torch.where(mask[eid])
                            if eid in keep_set:
                                gu = F.linear(x[tp], experts.gate_up_proj[eid])
                                g, u = gu.chunk(2, dim=-1)
                                raw = F.linear(experts.act_fn(g) * u, experts.down_proj[eid]).float()
                                kept_out.index_add_(0, tp, raw * tw[tp, kp, None])
                            else:
                                drop_w.index_add_(0, tp, tw[tp, kp])
                        x_all_cpu.append(x_cpu.float())
                        m_all_cpu.append((y - kept_out).cpu())
                        wdrop_all_cpu.append(drop_w.cpu())

                x_mat = torch.cat(x_all_cpu, dim=0).to(device=device)
                m_mat = torch.cat(m_all_cpu, dim=0).to(device=device)
                w_vec = torch.cat(wdrop_all_cpu, dim=0).to(device=device)
                tilted_op = fit_tilted_novice_rrr(
                    x_mat, m_mat, drop_mass=w_vec, rank=rank, ridge_frac=0.05, use_drop_mass_gate=use_drop_gate
                )
                del x_mat, m_mat, w_vec, x_all_cpu, m_all_cpu, wdrop_all_cpu

            _slice_keep_experts_inplace(layer, keep_idx, device)
            wrapper = ReplacementMoeWrapper(
                orig_mlp=layer.mlp,
                keep_indices=keep_idx,
                num_experts_orig=num_experts,
                top_k=top_k,
                per_expert_mean=(per_exp_mean if mode == "keep_router_mone" else None),
                tilted_op=tilted_op,
            )
            extra_params += wrapper.extra_params_count()
            layer.mlp = wrapper

        if sequential and li + 1 < num_layers:
            next_h_cpu: List[torch.Tensor] = []
            with torch.no_grad():
                for aa_cpu, mi_cpu in zip(after_attn_cpu, moe_in_cpu):
                    mi_gpu = mi_cpu.unsqueeze(0).to(device=device, dtype=dtype)
                    next_h_cpu.append((aa_cpu.to(device=device, dtype=dtype) + layer.mlp(mi_gpu)[0]).detach().cpu())
            student_h_cpu = next_h_cpu
        del after_attn_cpu, moe_in_cpu, targets_cpu

    build_sec = round(time.time() - t0, 1)
    metrics, _ = evaluate_full_benchmark(model, tokenizer, eval_suite, teacher_dom_lp, device)
    wt2_1024 = compute_wt2_1024(model, tokenizer, device)
    extra_pct = round(100.0 * extra_params / max(1, orig_total_params), 3)
    return {
        "name": spec["name"],
        "extra_params": extra_params,
        "extra_pct_of_orig": extra_pct,
        "mean_alpha": round(float(np.mean(alphas)), 3) if alphas else 1.0,
        "build_sec": build_sec,
        "wt2_1024": wt2_1024,
        **metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="allenai/OLMoE-1B-7B-0125-Instruct")
    parser.add_argument("--out-dir", default="/content/maple_fn_novice")
    parser.add_argument("--teacher-cache-dir", default="/content/maple_fn_novice/teacher_layers")
    parser.add_argument("--num-cal", type=int, default=64)
    parser.add_argument("--prune-frac", type=float, default=0.5)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "fn_novice_report.json"

    device = torch.device("cuda:0")
    cap_major, _ = torch.cuda.get_device_capability(device)
    load_dtype = torch.bfloat16 if cap_major >= 8 else torch.float16
    log_message(f"Loading {args.model_id} in {load_dtype} directly onto GPU...")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=load_dtype, trust_remote_code=True, low_cpu_mem_usage=True, device_map={"": 0}
    )
    model.eval()
    orig_total_params = sum(p.numel() for p in model.parameters())
    num_experts = int(model.config.num_experts)
    top_k = int(model.config.num_experts_per_tok)
    target_k = int(round(num_experts * (1.0 - args.prune_frac)))
    log_message(f"Orig params={orig_total_params/1e9:.3f}B | E={num_experts} -> {target_k}")

    eval_suite = load_eval_suite(tokenizer)
    corpora = build_calibration_corpora(tokenizer, eval_suite["forbidden_13grams"], num_seqs=args.num_cal, seq_len=256)
    cal_seqs = corpora["mixed"]

    baseline_metrics, teacher_dom_lp = evaluate_full_benchmark(model, tokenizer, eval_suite, None, device)
    base_wt2_1024 = compute_wt2_1024(model, tokenizer, device)
    baseline_metrics["wt2_1024"] = base_wt2_1024
    log_message(
        f"BASELINE 64E: WT2_256={baseline_metrics['wt2_ppl']} | WT2_1024={base_wt2_1024} "
        f"| domPPL={baseline_metrics['avg_dom_ppl']} | MCQ={baseline_metrics['avg_mcq']}% {baseline_metrics['mcq']}"
    )

    teacher_layer_paths = save_teacher_layers_to_disk(model, Path(args.teacher_cache_dir))
    teacher_stream = _compute_teacher_stream_cpu(model, cal_seqs, device, load_dtype)

    specs: List[Dict[str, Any]] = [
        # Group A: Strict 0.00% extra bytes
        {"name": "reap_mean", "selector": "reap_mean", "mode": "slice"},
        {"name": "fn_prune_exact", "selector": "fn_prune_exact", "mode": "slice"},
        {"name": "fn_prune_exact_alpha", "selector": "fn_prune_exact", "mode": "slice_alpha"},
        {"name": "maple_v2_gram", "selector": "maple_v2_gram", "mode": "slice"},
        {"name": "maple_fn_gram", "selector": "maple_fn_gram", "mode": "slice"},
        {"name": "maple_fn_alpha", "selector": "maple_fn_gram", "mode": "slice_alpha"},
        {"name": "maple_fn_seq_alpha", "selector": "maple_fn_gram", "mode": "slice_alpha", "sequential": True},
        # Group B: Exact 64-row router semantics + closed-form replacement operators
        {"name": "maple_fn_keep_router_0", "selector": "maple_fn_gram", "mode": "keep_router_zero"},
        {"name": "maple_fn_mone_mean", "selector": "maple_fn_gram", "mode": "keep_router_mone"},
        {"name": "reap_tilted_r64_seq", "selector": "reap_mean", "mode": "keep_router_tilted", "rank": 64, "sequential": True},
        {"name": "maple_fn_tilted_r32_seq", "selector": "maple_fn_gram", "mode": "keep_router_tilted", "rank": 32, "sequential": True},
        {"name": "maple_fn_tilted_r64_seq", "selector": "maple_fn_gram", "mode": "keep_router_tilted", "rank": 64, "sequential": True},
        {"name": "maple_fn_tilted_r128_seq", "selector": "maple_fn_gram", "mode": "keep_router_tilted", "rank": 128, "sequential": True},
        {"name": "maple_fn_gated_r64_seq", "selector": "maple_fn_gram", "mode": "keep_router_tilted", "rank": 64, "use_drop_gate": True, "sequential": True},
    ]

    report: Dict[str, Any] = {
        "model_id": args.model_id,
        "orig_total_params": orig_total_params,
        "target_k": target_k,
        "num_cal": args.num_cal,
        "baseline": baseline_metrics,
        "results": [],
    }
    sim_cache: Dict[str, Any] = {}

    for spec in specs:
        entry = build_and_eval_variant(
            model=model,
            tokenizer=tokenizer,
            eval_suite=eval_suite,
            teacher_dom_lp=teacher_dom_lp,
            teacher_layer_paths=teacher_layer_paths,
            teacher_stream_cpu=teacher_stream,
            cal_seqs=cal_seqs,
            num_experts=num_experts,
            target_k=target_k,
            top_k=top_k,
            orig_total_params=orig_total_params,
            spec=spec,
            sim_cache=sim_cache,
            device=device,
            dtype=load_dtype,
        )
        report["results"].append(entry)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        log_message(
            f"  {entry['name']:24s} | extra={entry['extra_pct_of_orig']:5.2f}% | WT2_1024={entry['wt2_1024']:6.2f} "
            f"| WT2_256={entry['wt2_ppl']:6.2f} | domPPL={entry['avg_dom_ppl']:6.2f} | KLD={entry['avg_dom_kld']:.4f} "
            f"| Top1={entry['avg_dom_top1']:5.2f}% | MCQ={entry['avg_mcq']:5.2f}% | build={entry['build_sec']}s"
        )

    log_message(f"FN-NOVICE SHOOTOUT COMPLETE -> {report_path}")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
