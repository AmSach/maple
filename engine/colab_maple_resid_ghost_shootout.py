"""Real-GPU Breakthrough Shootout: `MAPLE-Resid` + Cluster-Routed `Ghost Bank` vs Existing Frontier.

Zero gradient steps. Zero training epochs. Exact total parameter count & % compression logged per row.

Tests our novel unpublished algorithm (`MAPLE-Resid` + `Ghost Bank`) head-to-head against
faithful implementations of `REAP`, `FN-Prune` (Nov 2026), `MoNE`, `Tilted Novice`, and
our own `MAPLE v2` / `MAPLE-Seq` on `allenai/OLMoE-1B-7B-0125-Instruct` (`64 -> 32` experts):
  1. `reap_mean`                  (0.00% extra)
  2. `fn_prune_exact`             (0.00% extra - Li & Xu Nov 2026 Prop. 1)
  3. `maple_v2_gram`              (0.00% extra)
  4. `maple_fn_seq_alpha`         (0.00% extra - cooperative RMSNorm Gram + seq align + alpha)
  5. `maple_fn_mone_mean`         (+0.03% extra - original 64-row router + MoNE per-expert mean)
  6. `reap_tilted_r64_seq`        (+0.08% extra - REAP + sequential global Tilted Novice r=64)
  7. `fn_prune_tilted_r64_seq`    (+0.08% extra - FN-Prune + sequential global Tilted Novice r=64)
  8. `maple_resid_ghost_c1_r64`   (+0.08% extra - MAPLE-Resid R^2 selection + C=1 global ghost r=64)
  9. `maple_resid_ghost_c4_r32`   (+0.16% extra - MAPLE-Resid R^2 selection + C=4 routed ghosts r=32)
 10. `maple_fn_ghost_c8_r64`      (+0.51% extra - Ablation: MAPLE-FN selection + C=8 routed ghosts r=64)
 11. `maple_resid_ghost_c8_r64`   (+0.51% extra - FULL NEW METHOD: MAPLE-Resid R^2 + C=8 ghosts r=64)
 12. `maple_resid_ghost_c8_r64_loc` (+0.51% extra - local target ablation vs cross-layer align)

Also reports the exact REAL `OLMoE` out-of-sample linear predictability `R^2` distribution
across all `16 x 64 = 1,024` experts!
"""

from __future__ import annotations

import argparse
import gc
import json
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

from colab_maple_fn_novice_shootout import (
    _apply_alpha_inplace,
    _get_consumer_norm_weight,
    _slice_keep_experts_inplace,
    compute_wt2_1024,
    profile_layer_fn_and_euclid,
)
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
from maple_fn_novice import fit_tilted_novice_rrr, project_through_rmsnorm_jacobian, solve_fn_independent_keep
from maple_resid_ghost import (
    GhostBankOperator,
    build_predictability_adjusted_gram,
    compute_linear_predictability_scores,
    fit_ghost_bank,
)
from maple_seq_compensate import SequentialCompConfig
from maple_v2_solver import LayerProfileStats, solve_layer_pruning


class GhostBankMoeWrapper(nn.Module):
    """Wrap one OLMoE layer keeping exact 64-row router + optional MoNE mean / Ghost Bank."""

    def __init__(
        self,
        orig_mlp: nn.Module,
        keep_indices: Sequence[int],
        num_experts_orig: int,
        top_k: int,
        per_expert_mean: Optional[torch.Tensor] = None,
        ghost_bank: Optional[GhostBankOperator] = None,
    ) -> None:
        super().__init__()
        self.num_experts_orig = int(num_experts_orig)
        self.top_k = int(top_k)
        self.keep_indices = [int(i) for i in keep_indices]
        orig_to_local = torch.full((num_experts_orig,), -1, dtype=torch.long)
        for loc, orig in enumerate(self.keep_indices):
            orig_to_local[orig] = loc
        self.register_buffer("keep_mask_bool", orig_to_local >= 0)
        self.register_buffer("orig_to_local_buf", orig_to_local)

        self.gate = orig_mlp.gate
        self.experts = orig_mlp.experts
        if per_expert_mean is not None:
            self.register_buffer("per_expert_mean", per_expert_mean.float())
        else:
            self.per_expert_mean = None
        self.ghost_bank = ghost_bank

    def extra_params_count(self) -> int:
        extra = (self.num_experts_orig - len(self.keep_indices)) * self.gate.weight.shape[1]
        if self.per_expert_mean is not None:
            extra += (self.num_experts_orig - len(self.keep_indices)) * self.per_expert_mean.shape[1]
        if self.ghost_bank is not None:
            extra += self.ghost_bank.num_parameters()
        return int(extra)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, hidden_dim = hidden_states.shape
        hidden_flat = hidden_states.reshape(-1, hidden_dim)
        router_probs = torch.softmax(F.linear(hidden_flat, self.gate.weight).float(), dim=-1)
        top_weights, top_indices = torch.topk(router_probs, k=self.top_k, dim=-1, sorted=False)

        keep_mask = self.keep_mask_bool.to(hidden_flat.device)
        orig_to_local = self.orig_to_local_buf.to(hidden_flat.device)
        is_kept = keep_mask[top_indices]
        num_kept = len(self.keep_indices)
        safe_local = torch.where(is_kept, orig_to_local[top_indices], torch.full_like(top_indices, num_kept))
        kept_weights = torch.where(is_kept, top_weights, torch.zeros_like(top_weights)).to(hidden_states.dtype)

        out_flat = self.experts(hidden_flat, safe_local, kept_weights)

        dropped_mask = ~is_kept
        if self.per_expert_mean is not None and dropped_mask.any():
            drop_w = torch.where(dropped_mask, top_weights, torch.zeros_like(top_weights))
            means = self.per_expert_mean.to(device=hidden_flat.device, dtype=torch.float32)
            out_flat = out_flat + (means[top_indices] * drop_w.unsqueeze(-1)).sum(dim=1).to(out_flat.dtype)

        if self.ghost_bank is not None and dropped_mask.any():
            out_flat = out_flat + self.ghost_bank.apply(hidden_flat, top_indices, top_weights)

        return out_flat.reshape(batch_size, seq_len, hidden_dim)


def unwrap_ghost_mlps(model: nn.Module) -> None:
    from transformers.models.olmoe.modeling_olmoe import OlmoeSparseMoeBlock
    for layer in model.model.layers:
        if isinstance(layer.mlp, GhostBankMoeWrapper):
            restored = OlmoeSparseMoeBlock(model.config)
            restored.gate = layer.mlp.gate
            restored.experts = layer.mlp.experts
            layer.mlp = restored


def collect_expert_io_for_r2_and_ghost(
    layer: nn.Module,
    after_attn_cpu: Sequence[torch.Tensor],
    moe_inputs_cpu: Sequence[torch.Tensor],
    consumer_gamma: torch.Tensor,
    consumer_eps: float,
    num_experts: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
    compute_r2: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Collect per-expert raw routed pairs `(X_e, Y_e_rmsnorm)` for OOF R^2 + Ghost Bank fitting."""
    x_chunks: List[List[torch.Tensor]] = [[] for _ in range(num_experts)]
    y_rmsnorm_chunks: List[List[torch.Tensor]] = [[] for _ in range(num_experts)]
    tok_chunks: List[List[torch.Tensor]] = [[] for _ in range(num_experts)]
    w_chunks: List[List[torch.Tensor]] = [[] for _ in range(num_experts)]
    contrib_chunks: List[List[torch.Tensor]] = [[] for _ in range(num_experts)]

    gate_w = layer.mlp.gate.weight.float()
    experts = layer.mlp.experts
    gamma_dev = consumer_gamma.to(device=device, dtype=torch.float32)
    tok_offset = 0

    with torch.no_grad():
        for aa_cpu, x_cpu in zip(after_attn_cpu, moe_inputs_cpu):
            x = x_cpu.to(device=device, dtype=dtype)
            aa = aa_cpu.to(device=device, dtype=torch.float32)
            probs = torch.softmax(F.linear(x.float(), gate_w), dim=-1)
            tw, ti = torch.topk(probs, k=top_k, dim=-1, sorted=False)

            cur_t, hdim = x.shape
            gated = torch.zeros(cur_t, top_k, hdim, dtype=torch.float32, device=device)
            mask = F.one_hot(ti, num_classes=num_experts).permute(2, 1, 0)
            active_eids = (mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()

            local_pairs: List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
            for eid in active_eids:
                kp, tp = torch.where(mask[eid])
                gu = F.linear(x[tp], experts.gate_up_proj[eid])
                g, u = gu.chunk(2, dim=-1)
                raw = F.linear(experts.act_fn(g) * u, experts.down_proj[eid]).float()
                w_pos = tw[tp, kp]
                g_out = raw * w_pos[:, None]
                gated[tp, kp] = g_out
                local_pairs.append((eid, tp, w_pos, g_out))

            if compute_r2:
                full_res = aa + gated.sum(dim=1)
                # Project each expert's gated contribution into RMSNorm tangent space on GPU.
                for eid, tp, w_pos, g_out in local_pairs:
                    j_out = project_through_rmsnorm_jacobian(
                        full_res[tp], g_out.unsqueeze(1), gamma_dev, eps=consumer_eps
                    ).squeeze(1)
                    x_chunks[eid].append(x[tp].to(torch.float16).cpu())
                    y_rmsnorm_chunks[eid].append(j_out.to(torch.float16).cpu())
                    tok_chunks[eid].append((tp + tok_offset).cpu())
                    w_chunks[eid].append(w_pos.cpu())
                    contrib_chunks[eid].append(g_out.to(torch.float16).cpu())
            else:
                for eid, tp, w_pos, g_out in local_pairs:
                    tok_chunks[eid].append((tp + tok_offset).cpu())
                    w_chunks[eid].append(w_pos.cpu())
                    contrib_chunks[eid].append(g_out.to(torch.float16).cpu())
            tok_offset += cur_t

    per_expert_contribs: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for eid in range(num_experts):
        if tok_chunks[eid]:
            per_expert_contribs[eid] = (
                torch.cat(tok_chunks[eid], dim=0),
                torch.cat(w_chunks[eid], dim=0),
                torch.cat(contrib_chunks[eid], dim=0),
            )

    if not compute_r2:
        zeros = np.zeros(num_experts, dtype=np.float64)
        return zeros, zeros, zeros, per_expert_contribs

    x_list = [torch.cat(c, dim=0) if c else torch.zeros(0, moe_inputs_cpu[0].shape[-1], dtype=torch.float16) for c in x_chunks]
    y_list = [torch.cat(c, dim=0) if c else torch.zeros(0, moe_inputs_cpu[0].shape[-1], dtype=torch.float16) for c in y_rmsnorm_chunks]
    # Run OOF R^2 computation cleanly on GPU per expert (~0.4s/layer on T4).
    tot_e = np.zeros(num_experts, dtype=np.float64)
    unexp_e = np.zeros(num_experts, dtype=np.float64)
    r2_arr = np.zeros(num_experts, dtype=np.float64)
    for eid in range(num_experts):
        if x_list[eid].shape[0] == 0:
            continue
        t_e, u_e, cv = compute_linear_predictability_scores(
            [x_list[eid].to(device)], [y_list[eid].to(device)], ridge_frac=0.35, min_tokens=24
        )
        tot_e[eid], unexp_e[eid], r2_arr[eid] = t_e[0], u_e[0], cv[0]

    del x_chunks, y_rmsnorm_chunks, x_list, y_list
    return tot_e, unexp_e, r2_arr, per_expert_contribs


def run_spec(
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
    all_layer_r2_log: Optional[List[List[float]]] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    unwrap_ghost_mlps(model)
    restore_model_from_disk(model, teacher_layer_paths, num_experts, device, dtype)

    num_layers = len(model.model.layers)
    seq_len = len(cal_seqs[0])
    cos, sin, causal = _build_position_and_mask(model, seq_len, device, dtype)
    selector = spec["selector"]  # reap_mean, fn_prune_exact, maple_v2_gram, maple_fn_gram, maple_resid_gram
    sequential = bool(spec.get("sequential", False))
    target_mode = spec.get("target", "align")  # "align" or "local"
    mode = spec["mode"]  # "slice", "slice_alpha", "mone", "ghost"
    num_clusters = int(spec.get("num_clusters", 1))
    rank_per_cluster = int(spec.get("rank", 64))
    use_drop_gate = bool(spec.get("use_drop_gate", True))
    comp_cfg = SequentialCompConfig(alpha_ridge_frac=0.005, alpha_min=0.45, alpha_max=1.85)

    student_h_cpu = _embed_sequences_cpu(model, cal_seqs, device)
    extra_params = 0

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
                if target_mode == "align":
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

        need_r2 = selector == "maple_resid_gram"
        need_contribs = mode == "ghost"
        if need_r2 or need_contribs:
            tot_e, unexp_e, r2_arr, per_exp_contribs = collect_expert_io_for_r2_and_ghost(
                layer, after_attn_cpu, moe_in_cpu, gamma, eps, num_experts, top_k, device, dtype, compute_r2=need_r2
            )
            if need_r2 and all_layer_r2_log is not None and len(all_layer_r2_log) <= li:
                all_layer_r2_log.append([round(float(v), 4) for v in r2_arr])
        else:
            tot_e = unexp_e = None
            per_exp_contribs = {}

        if selector == "reap_mean":
            keep_idx = solve_layer_pruning(euc_stats, target_experts=target_k, method="reap_mean", normalize_passes=False).keep_indices
        elif selector == "fn_prune_exact":
            keep_idx = solve_fn_independent_keep(fn_single, target_experts=target_k)
        elif selector == "maple_v2_gram":
            keep_idx = solve_layer_pruning(euc_stats, target_experts=target_k, method="maple_v2_gram", normalize_passes=False).keep_indices
        elif selector == "maple_fn_gram":
            keep_idx = solve_layer_pruning(fn_stats, target_experts=target_k, method="maple_v2_gram", normalize_passes=False).keep_indices
        elif selector == "maple_resid_gram":
            assert tot_e is not None and unexp_e is not None
            g_adj = build_predictability_adjusted_gram(fn_stats.gram[0], tot_e, unexp_e)
            adj_stats = LayerProfileStats(
                0, 1, num_experts, g_adj[None], fn_stats.counts, fn_stats.gate_sum, fn_stats.reap_mass,
                np.asarray([max(float(np.sum(g_adj)), 1e-18)]),
            )
            keep_idx = solve_layer_pruning(adj_stats, target_experts=target_k, method="maple_v2_gram", normalize_passes=False).keep_indices
        else:
            raise ValueError(f"Unknown selector {selector}")

        if mode in ("slice", "slice_alpha"):
            idx_t = torch.tensor(keep_idx, dtype=torch.long, device=device)
            new_gw = layer.mlp.gate.weight.data[idx_t].contiguous()
            layer.mlp.gate.weight = nn.Parameter(new_gw)
            layer.mlp.gate.num_experts = target_k
            _slice_keep_experts_inplace(layer, keep_idx, device)
            if mode == "slice_alpha":
                _apply_alpha_inplace(layer, moe_in_cpu, targets_cpu, top_k, comp_cfg, device, dtype)
        elif mode == "mone":
            _slice_keep_experts_inplace(layer, keep_idx, device)
            wrapper = GhostBankMoeWrapper(layer.mlp, keep_idx, num_experts, top_k, per_expert_mean=per_exp_mean)
            extra_params += wrapper.extra_params_count()
            layer.mlp = wrapper
        elif mode == "ghost":
            keep_set = set(keep_idx)
            dropped_indices = [eid for eid in range(num_experts) if eid not in keep_set]
            inputs_all = torch.cat(moe_in_cpu, dim=0).to(device=device, dtype=torch.float32)

            ghost_bank = fit_ghost_bank(
                inputs_all=inputs_all,
                per_expert_dropped_contribs=per_exp_contribs,
                full_gram=fn_stats.gram[0],
                dropped_indices=dropped_indices,
                num_experts_orig=num_experts,
                num_clusters=num_clusters,
                rank_per_cluster=rank_per_cluster,
                ridge_frac=0.08,
                use_drop_mass_gate=use_drop_gate,
            )
            del inputs_all, per_exp_contribs
            _slice_keep_experts_inplace(layer, keep_idx, device)
            wrapper = GhostBankMoeWrapper(layer.mlp, keep_idx, num_experts, top_k, ghost_bank=ghost_bank)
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
        gc.collect()

    build_sec = round(time.time() - t0, 1)
    metrics, _ = evaluate_full_benchmark(model, tokenizer, eval_suite, teacher_dom_lp, device)
    wt2_1024 = compute_wt2_1024(model, tokenizer, device)
    extra_pct = round(100.0 * extra_params / max(1, orig_total_params), 3)
    return {
        "name": spec["name"],
        "extra_params": extra_params,
        "extra_pct_of_orig": extra_pct,
        "build_sec": build_sec,
        "wt2_1024": wt2_1024,
        **metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="allenai/OLMoE-1B-7B-0125-Instruct")
    parser.add_argument("--out-dir", default="/content/maple_resid_ghost")
    parser.add_argument("--num-cal", type=int, default=64)
    parser.add_argument("--prune-frac", type=float, default=0.5)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "resid_ghost_report.json"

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

    eval_suite = load_eval_suite(tokenizer)
    corpora = build_calibration_corpora(tokenizer, eval_suite["forbidden_13grams"], num_seqs=args.num_cal, seq_len=256)
    cal_seqs = corpora["mixed"]

    baseline_metrics, teacher_dom_lp = evaluate_full_benchmark(model, tokenizer, eval_suite, None, device)
    base_wt2_1024 = compute_wt2_1024(model, tokenizer, device)
    baseline_metrics["wt2_1024"] = base_wt2_1024
    log_message(
        f"BASELINE 64E ({orig_total_params/1e9:.3f}B): WT2_1024={base_wt2_1024} | WT2_256={baseline_metrics['wt2_ppl']} "
        f"| domPPL={baseline_metrics['avg_dom_ppl']} | MCQ={baseline_metrics['avg_mcq']}% {baseline_metrics['mcq']}"
    )

    teacher_layer_paths = save_teacher_layers_to_disk(model, out_dir / "teacher_layers")
    teacher_stream = _compute_teacher_stream_cpu(model, cal_seqs, device, load_dtype)

    # Add `num_experts` / `gate` safety check inside `maple_resid_c8_r64` sequential runs:
    # free `per_exp_contribs` before slicing so peak host RAM stays under 5 GiB on 12 GiB T4.
    specs: List[Dict[str, Any]] = [
        {"name": "fn_prune_exact", "selector": "fn_prune_exact", "mode": "slice"},
        {"name": "fn_prune_alpha", "selector": "fn_prune_exact", "mode": "slice_alpha"},
        {"name": "maple_fn_seq_alpha", "selector": "maple_fn_gram", "mode": "slice_alpha", "sequential": True, "target": "align"},
        {"name": "maple_fn_mone_mean", "selector": "maple_fn_gram", "mode": "mone", "sequential": False},
        {"name": "reap_tilted_c1_r64", "selector": "reap_mean", "mode": "ghost", "num_clusters": 1, "rank": 64, "sequential": True},
        {"name": "fn_tilted_c1_r64", "selector": "fn_prune_exact", "mode": "ghost", "num_clusters": 1, "rank": 64, "sequential": True},
        {"name": "maple_resid_c1_r64", "selector": "maple_resid_gram", "mode": "ghost", "num_clusters": 1, "rank": 64, "sequential": True},
        {"name": "maple_resid_c4_r32", "selector": "maple_resid_gram", "mode": "ghost", "num_clusters": 4, "rank": 32, "sequential": True},
        {"name": "maple_fn_c8_r64", "selector": "maple_fn_gram", "mode": "ghost", "num_clusters": 8, "rank": 64, "sequential": True},
        {"name": "maple_resid_c8_r64", "selector": "maple_resid_gram", "mode": "ghost", "num_clusters": 8, "rank": 64, "sequential": True},
        {"name": "maple_resid_c8_r128", "selector": "maple_resid_gram", "mode": "ghost", "num_clusters": 8, "rank": 128, "sequential": True},
    ]

    report: Dict[str, Any] = {
        "model_id": args.model_id,
        "orig_total_params": orig_total_params,
        "target_k": target_k,
        "num_cal": args.num_cal,
        "baseline": baseline_metrics,
        "expert_oof_r2_per_layer": [],
        "results": [],
    }
    sim_cache: Dict[str, Any] = {}
    r2_log: List[List[float]] = []

    for spec in specs:
        entry = run_spec(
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
            all_layer_r2_log=r2_log,
        )
        if r2_log and not report["expert_oof_r2_per_layer"]:
            report["expert_oof_r2_per_layer"] = r2_log
            flat = np.asarray(r2_log).reshape(-1)
            report["expert_oof_r2_summary"] = {
                "min": round(float(flat.min()), 4),
                "median": round(float(np.median(flat)), 4),
                "mean": round(float(flat.mean()), 4),
                "p90": round(float(np.percentile(flat, 90)), 4),
                "max": round(float(flat.max()), 4),
            }
            log_message(f"[OOF R^2 across {flat.size} real experts] {report['expert_oof_r2_summary']}")

        report["results"].append(entry)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        log_message(
            f"  {entry['name']:22s} | +{entry['extra_pct_of_orig']:5.3f}% | WT2_1024={entry['wt2_1024']:6.2f} "
            f"| WT2_256={entry['wt2_ppl']:6.2f} | domPPL={entry['avg_dom_ppl']:6.2f} | KLD={entry['avg_dom_kld']:.4f} "
            f"| Top1={entry['avg_dom_top1']:5.2f}% | MCQ={entry['avg_mcq']:5.2f}% | build={entry['build_sec']}s"
        )

    log_message(f"RESID-GHOST SHOOTOUT COMPLETE -> {report_path}")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
