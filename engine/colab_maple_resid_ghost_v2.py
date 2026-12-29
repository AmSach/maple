"""Fast VRAM-Packed `MAPLE-Resid` + Cluster-Routed `Ghost Bank` Shootout (`v2`, ZERO OOM, ZERO TRAINING).

Key fixes from v1:
  1. **Zero OOM**: physically slices dropped experts OFF GPU (`12.9 -> 6.5 GiB`) BEFORE
     calling `fit_ghost_bank()` (leaving **`6.5+ GiB` free VRAM** instead of `113 MiB`!).
  2. **Uses VRAM to the brim (`~85-90%`) during evaluation**: auto-picks `ppl_batch_size=8`
     and `mcq_batch_size=32` on sliced 32E models (~2.5x faster scoring!).
  3. **Uses winning Euclidean Gram (`MAPLE v2`)** instead of `1/v_t` RMSNorm Jacobian
     (which lost `0.959 -> 1.184` KLD in v1), and tests **joint Ridge-unshrinking
     scalar rescaling** on the Ghost Bank (`ghost_scale`)!
  4. **Apples-to-apples comparisons** (`OLMoE-1B-7B`, `64 -> 32`, `WT2_1024`, `WT2_256`,
     `Code/Math/Prose` PPL+KLD+Top-1, `6`-task zero-shot MCQ, exact `%` extra params):
       - `maple_v2_seq_alpha`       (0.00% extra - our reigning pure-pruning winner!)
       - `reap_tilted_c1_r64`       (+0.08% extra - REAP + global Tilted Novice r=64)
       - `fn_tilted_c1_r64`         (+0.08% extra - FN-Prune + global Tilted Novice r=64)
       - `maple_v2_c1_r64`          (+0.08% extra - MAPLE v2 + global Tilted Novice r=64)
       - `maple_resid_c1_r64`       (+0.08% extra - NEW R^2 selection + global Ghost r=64)
       - `maple_resid_c4_r32`       (+0.16% extra - NEW R^2 + 4 routed Ghosts r=32)
       - `maple_v2_c8_r64`          (+0.50% extra - ablation: v2 + 8 routed Ghosts r=64)
       - `maple_resid_c8_r64`       (+0.50% extra - NEW R^2 + 8 routed Ghosts r=64)
       - `maple_resid_c8_r64_js`    (+0.50% extra - NEW R^2 + 8 routed Ghosts + joint rescale!)
       - `maple_resid_c8_r128_js`   (+0.98% extra - NEW R^2 + 8 routed Ghosts r=128 + joint rescale!)
       - `maple_resid_c16_r64_js`   (+0.98% extra - NEW R^2 + 16 routed Ghosts r=64 + joint rescale!)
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
from colab_maple_resid_ghost_shootout import GhostBankMoeWrapper, unwrap_ghost_mlps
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
from maple_fn_novice import TiltedNoviceOperator, solve_fn_independent_keep
from maple_resid_ghost import (
    GhostBankOperator,
    build_predictability_adjusted_gram,
    compute_linear_predictability_scores,
    fit_ghost_bank,
)
from maple_seq_compensate import SequentialCompConfig
from maple_v2_solver import LayerProfileStats, solve_layer_pruning


def collect_euclid_io_for_r2_and_ghost(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    num_experts: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
    compute_r2: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Collect per-expert raw Euclidean routed IO pairs for OOF R^2 and Ghost Bank fitting."""
    x_chunks: List[List[torch.Tensor]] = [[] for _ in range(num_experts)]
    y_chunks: List[List[torch.Tensor]] = [[] for _ in range(num_experts)]
    tok_chunks: List[List[torch.Tensor]] = [[] for _ in range(num_experts)]
    w_chunks: List[List[torch.Tensor]] = [[] for _ in range(num_experts)]
    contrib_chunks: List[List[torch.Tensor]] = [[] for _ in range(num_experts)]

    gate_w = layer.mlp.gate.weight.float()
    experts = layer.mlp.experts
    tok_offset = 0

    with torch.no_grad():
        for x_cpu in moe_inputs_cpu:
            x = x_cpu.to(device=device, dtype=dtype)
            probs = torch.softmax(F.linear(x.float(), gate_w), dim=-1)
            tw, ti = torch.topk(probs, k=top_k, dim=-1, sorted=False)
            mask = F.one_hot(ti, num_classes=num_experts).permute(2, 1, 0)
            active_eids = (mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
            for eid in active_eids:
                kp, tp = torch.where(mask[eid])
                gu = F.linear(x[tp], experts.gate_up_proj[eid])
                g, u = gu.chunk(2, dim=-1)
                raw = F.linear(experts.act_fn(g) * u, experts.down_proj[eid]).float()
                w_pos = tw[tp, kp]
                g_out = (raw * w_pos[:, None]).to(torch.float16).cpu()
                tok_chunks[eid].append((tp + tok_offset).cpu())
                w_chunks[eid].append(w_pos.cpu())
                contrib_chunks[eid].append(g_out)
                if compute_r2:
                    x_chunks[eid].append(x[tp].to(torch.float16).cpu())
                    y_chunks[eid].append(g_out)
            tok_offset += x.shape[0]

    per_expert_contribs: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for eid in range(num_experts):
        if tok_chunks[eid]:
            per_expert_contribs[eid] = (
                torch.cat(tok_chunks[eid], dim=0),
                torch.cat(w_chunks[eid], dim=0),
                torch.cat(contrib_chunks[eid], dim=0),
            )

    if not compute_r2:
        z = np.zeros(num_experts, dtype=np.float64)
        return z, z, z, per_expert_contribs

    tot_e = np.zeros(num_experts, dtype=np.float64)
    unexp_e = np.zeros(num_experts, dtype=np.float64)
    r2_arr = np.zeros(num_experts, dtype=np.float64)
    for eid in range(num_experts):
        if not x_chunks[eid]:
            continue
        xe = torch.cat(x_chunks[eid], dim=0).to(device)
        ye = torch.cat(y_chunks[eid], dim=0).to(device)
        t_e, u_e, cv = compute_linear_predictability_scores([xe], [ye], ridge_frac=0.35, min_tokens=24)
        tot_e[eid], unexp_e[eid], r2_arr[eid] = t_e[0], u_e[0], cv[0]
        del xe, ye
    del x_chunks, y_chunks
    return tot_e, unexp_e, r2_arr, per_expert_contribs


def apply_joint_ghost_rescale(
    wrapper: GhostBankMoeWrapper,
    moe_inputs_cpu: Sequence[torch.Tensor],
    targets_cpu: Sequence[torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
    min_scale: float = 0.70,
    max_scale: float = 1.60,
) -> float:
    """Undo Ridge shrinkage inside Ghost Bank via exact 1-parameter closed-form least squares!

    Solves:
      min_{beta} sum_t || (y_kept(t) + beta * g_bank(t)) - y_target(t) ||_2^2
      => beta = <g_bank, y_target - y_kept> / (||g_bank||^2 + eps)
    Folds `beta` straight into every Ghost Expert's `mean_output` and `proj_out` (0 extra params!).
    """
    if wrapper.ghost_bank is None:
        return 1.0
    num = 0.0
    den = 0.0
    with torch.no_grad():
        for x_cpu, y_cpu in zip(moe_inputs_cpu, targets_cpu):
            x = x_cpu.to(device=device, dtype=dtype)
            y = y_cpu.to(device=device, dtype=torch.float32)
            probs = torch.softmax(F.linear(x, wrapper.gate.weight).float(), dim=-1)
            tw, ti = torch.topk(probs, k=wrapper.top_k, dim=-1, sorted=False)
            keep_mask = wrapper.keep_mask_bool.to(device)
            orig_to_local = wrapper.orig_to_local_buf.to(device)
            is_kept = keep_mask[ti]
            num_kept = len(wrapper.keep_indices)
            safe_local = torch.where(is_kept, orig_to_local[ti], torch.full_like(ti, num_kept))
            kept_w = torch.where(is_kept, tw, torch.zeros_like(tw)).to(dtype)
            y_kept = wrapper.experts(x, safe_local, kept_w).float()
            g_out = wrapper.ghost_bank.apply(x, ti, tw).float()
            residual = y - y_kept
            num += float((g_out * residual).sum().item())
            den += float((g_out * g_out).sum().item())
    beta = 1.0 if den < 1e-12 else max(min_scale, min(max_scale, num / den))
    new_ops: List[TiltedNoviceOperator] = []
    for op in wrapper.ghost_bank.cluster_operators:
        new_ops.append(
            TiltedNoviceOperator(
                mean_input=op.mean_input,
                mean_output=op.mean_output * beta,
                proj_in=op.proj_in,
                proj_out=op.proj_out * beta,
                use_drop_mass_gate=op.use_drop_mass_gate,
                rank=op.rank,
            )
        )
    wrapper.ghost_bank = GhostBankOperator(
        cluster_operators=tuple(new_ops),
        expert_to_cluster=wrapper.ghost_bank.expert_to_cluster,
    )
    return beta


def pick_auto_eval_batches(device: torch.device) -> Tuple[int, int]:
    """Pack free VRAM safely up toward ~85-90% during evaluation (scales from 15 GiB T4 to 80 GiB H100/A100)."""
    free_bytes, _total = torch.cuda.mem_get_info(device)
    free_gb = free_bytes / (1024 ** 3)
    if free_gb >= 40.0:
        return 32, 128
    if free_gb >= 20.0:
        return 20, 80
    if free_gb >= 12.0:
        return 12, 48
    if free_gb >= 5.0:
        return 8, 32
    if free_gb >= 2.5:
        return 4, 16
    return 2, 4


def run_spec_v2(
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
    selector = spec["selector"]
    sequential = bool(spec.get("sequential", True))
    mode = spec["mode"]  # "slice_alpha" or "ghost"
    num_clusters = int(spec.get("num_clusters", 1))
    rank_per_cluster = int(spec.get("rank", 64))
    joint_rescale = bool(spec.get("joint_rescale", False))
    comp_cfg = SequentialCompConfig(alpha_ridge_frac=0.005, alpha_min=0.45, alpha_max=1.85)

    student_h_cpu = _embed_sequences_cpu(model, cal_seqs, device)
    extra_params = 0
    betas: List[float] = []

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
                aa, mi, _fo = _olmoe_layer_forward_components(layer, h_gpu, cos, sin, causal)
                after_attn_cpu.append(aa[0].detach().cpu())
                moe_in_cpu.append(mi[0].detach().cpu())
                t_next = teacher_stream_cpu[li + 1][s_idx].to(device=device, dtype=torch.float32)
                targets_cpu.append((t_next - aa[0].float()).to(torch.float16).cpu())

        if use_cache:
            euc_stats, _fn_stats, fn_single, _means = sim_cache[li]
        else:
            euc_stats, _fn_stats, fn_single, _means = profile_layer_fn_and_euclid(
                layer, after_attn_cpu, moe_in_cpu, gamma, eps, num_experts, top_k, device, dtype
            )
            if not sequential:
                sim_cache[li] = (euc_stats, _fn_stats, fn_single, _means)

        need_r2 = selector == "maple_resid_euclid"
        if need_r2 or mode == "ghost":
            tot_e, unexp_e, r2_arr, per_exp_contribs = collect_euclid_io_for_r2_and_ghost(
                layer, moe_in_cpu, num_experts, top_k, device, dtype, compute_r2=need_r2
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
        elif selector == "maple_resid_euclid":
            assert tot_e is not None and unexp_e is not None
            g_adj = build_predictability_adjusted_gram(euc_stats.gram[0], tot_e, unexp_e)
            adj_stats = LayerProfileStats(
                0, 1, num_experts, g_adj[None], euc_stats.counts, euc_stats.gate_sum, euc_stats.reap_mass,
                np.asarray([max(float(np.sum(g_adj)), 1e-18)]),
            )
            keep_idx = solve_layer_pruning(adj_stats, target_experts=target_k, method="maple_v2_gram", normalize_passes=False).keep_indices
        else:
            raise ValueError(f"Unknown selector {selector}")

        if mode == "slice_alpha":
            idx_t = torch.tensor(keep_idx, dtype=torch.long, device=device)
            layer.mlp.gate.weight = nn.Parameter(layer.mlp.gate.weight.data[idx_t].contiguous())
            layer.mlp.gate.num_experts = target_k
            _slice_keep_experts_inplace(layer, keep_idx, device)
            _apply_alpha_inplace(layer, moe_in_cpu, targets_cpu, top_k, comp_cfg, device, dtype)
        else:
            # Step 1: SLICE dropped experts OFF GPU FIRST -> frees VRAM immediately before Ghost Bank fit!
            keep_set = set(keep_idx)
            dropped_indices = [eid for eid in range(num_experts) if eid not in keep_set]
            _slice_keep_experts_inplace(layer, keep_idx, device)
            torch.cuda.empty_cache()

            # Step 2: Stream cluster-routed Ghost Bank covariances cleanly (64 MiB peak VRAM!).
            inputs_all = torch.cat(moe_in_cpu, dim=0).to(device=device, dtype=torch.float16)
            ghost_bank = fit_ghost_bank(
                inputs_all=inputs_all,
                per_expert_dropped_contribs=per_exp_contribs,
                full_gram=euc_stats.gram[0],
                dropped_indices=dropped_indices,
                num_experts_orig=num_experts,
                num_clusters=num_clusters,
                rank_per_cluster=rank_per_cluster,
                ridge_frac=0.08,
                use_drop_mass_gate=True,
            )
            del inputs_all, per_exp_contribs
            wrapper = GhostBankMoeWrapper(layer.mlp, keep_idx, num_experts, top_k, ghost_bank=ghost_bank)
            if joint_rescale:
                betas.append(apply_joint_ghost_rescale(wrapper, moe_in_cpu, targets_cpu, device, dtype))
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
        torch.cuda.empty_cache()

    build_sec = round(time.time() - t0, 1)
    ppl_bs, mcq_bs = pick_auto_eval_batches(device)
    metrics, _ = evaluate_full_benchmark(
        model, tokenizer, eval_suite, teacher_dom_lp, device, ppl_batch_size=ppl_bs, mcq_batch_size=mcq_bs
    )
    wt2_1024 = compute_wt2_1024(model, tokenizer, device)
    extra_pct = round(100.0 * extra_params / max(1, orig_total_params), 3)
    return {
        "name": spec["name"],
        "extra_params": extra_params,
        "extra_pct_of_orig": extra_pct,
        "mean_ghost_beta": round(float(np.mean(betas)), 3) if betas else 1.0,
        "eval_batches": f"{ppl_bs}/{mcq_bs}",
        "build_sec": build_sec,
        "wt2_1024": wt2_1024,
        **metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="allenai/OLMoE-1B-7B-0125-Instruct")
    parser.add_argument("--out-dir", default="/content/maple_resid_ghost_v2")
    parser.add_argument("--teacher-cache-dir", default="/content/maple_resid_ghost/teacher_layers")
    parser.add_argument("--num-cal", type=int, default=64)
    parser.add_argument("--prune-frac", type=float, default=0.5)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "resid_ghost_v2_report.json"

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

    baseline_metrics, teacher_dom_lp = evaluate_full_benchmark(
        model, tokenizer, eval_suite, None, device, ppl_batch_size=2, mcq_batch_size=4
    )
    base_wt2_1024 = compute_wt2_1024(model, tokenizer, device)
    baseline_metrics["wt2_1024"] = base_wt2_1024
    log_message(
        f"BASELINE 64E ({orig_total_params/1e9:.3f}B): WT2_1024={base_wt2_1024} | WT2_256={baseline_metrics['wt2_ppl']} "
        f"| domPPL={baseline_metrics['avg_dom_ppl']} | MCQ={baseline_metrics['avg_mcq']}%"
    )

    teacher_layer_paths = save_teacher_layers_to_disk(model, Path(args.teacher_cache_dir))
    teacher_stream = _compute_teacher_stream_cpu(model, cal_seqs, device, load_dtype)

    specs: List[Dict[str, Any]] = [
        {"name": "maple_v2_seq_alpha", "selector": "maple_v2_gram", "mode": "slice_alpha", "sequential": True},
        {"name": "reap_tilted_c1_r64", "selector": "reap_mean", "mode": "ghost", "num_clusters": 1, "rank": 64, "sequential": True},
        {"name": "fn_tilted_c1_r64", "selector": "fn_prune_exact", "mode": "ghost", "num_clusters": 1, "rank": 64, "sequential": True},
        {"name": "maple_v2_c1_r64", "selector": "maple_v2_gram", "mode": "ghost", "num_clusters": 1, "rank": 64, "sequential": True},
        {"name": "maple_resid_c1_r64", "selector": "maple_resid_euclid", "mode": "ghost", "num_clusters": 1, "rank": 64, "sequential": True},
        {"name": "maple_resid_c4_r32", "selector": "maple_resid_euclid", "mode": "ghost", "num_clusters": 4, "rank": 32, "sequential": True},
        {"name": "maple_v2_c8_r64", "selector": "maple_v2_gram", "mode": "ghost", "num_clusters": 8, "rank": 64, "sequential": True},
        {"name": "maple_resid_c8_r64", "selector": "maple_resid_euclid", "mode": "ghost", "num_clusters": 8, "rank": 64, "sequential": True},
        {"name": "maple_resid_c8_r64_js", "selector": "maple_resid_euclid", "mode": "ghost", "num_clusters": 8, "rank": 64, "sequential": True, "joint_rescale": True},
        {"name": "maple_resid_c8_r128_js", "selector": "maple_resid_euclid", "mode": "ghost", "num_clusters": 8, "rank": 128, "sequential": True, "joint_rescale": True},
        {"name": "maple_resid_c16_r64_js", "selector": "maple_resid_euclid", "mode": "ghost", "num_clusters": 16, "rank": 64, "sequential": True, "joint_rescale": True},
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
        entry = run_spec_v2(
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
            f"  {entry['name']:24s} | +{entry['extra_pct_of_orig']:5.3f}% | b={entry['mean_ghost_beta']:.2f} "
            f"| WT2_1024={entry['wt2_1024']:6.2f} | WT2_256={entry['wt2_ppl']:6.2f} | domPPL={entry['avg_dom_ppl']:6.2f} "
            f"| KLD={entry['avg_dom_kld']:.4f} | Top1={entry['avg_dom_top1']:5.2f}% | MCQ={entry['avg_mcq']:5.2f}% "
            f"| bs={entry['eval_batches']} | build={entry['build_sec']}s | eval={entry['eval_sec']}s"
        )

    log_message(f"RESID-GHOST V2 SHOOTOUT COMPLETE -> {report_path}")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
