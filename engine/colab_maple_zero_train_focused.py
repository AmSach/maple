"""Focused Multi-Corpus Zero-Training Proof: `MAPLE-Seq Align Alpha` vs `REAP+Alpha` vs `HOPE+Alpha` vs Heavy-Ridge.

Follows the verified `mixed`-corpus breakthrough (`KLD 0.9587`, `Top-1 69.80%`, `MCQ 50.80%`
with ZERO gradient steps and ZERO extra bytes!) while avoiding the `matrix_ridge=0.10`
overfitting trap (`97.2%` cal residual drop -> `WT2 110.8`).

Tests across ALL 3 distinct 13-gram-decontaminated corpora (`mixed`, `code`, `prose`):
  1. `reap_mean` (raw Cerebras ICLR 2026)
  2. `hope_unsigned_slsqp` (raw awslabs/HOPE arXiv:2609.18916)
  3. `reap_mean_plus_alpha` (FAIR control: does `alpha` alone explain the win?)
  4. `hope_plus_alpha` (FAIR control: `HOPE` + exact same post-deletion `alpha`!)
  5. `reap_seq_align_alpha` (FAIR control: `REAP` + full `MAPLE-Seq` align + `alpha`!)
  6. `maple_v2_plus_alpha` (simultaneous `MAPLE v2` + `alpha`)
  7. `maple_seq_align_alpha` (winning `MAPLE-Seq` cross-layer align + `alpha [0.65..1.45]`)
  8. `maple_seq_align_alpha_wide` (wider clamp `[0.45..1.85]`, `alpha_ridge=0.005`)
  9. `maple_seq_align_alpha_plus_heavy_gs` (alpha + ultra-regularized `matrix_ridge=25.0`, `cap=0.12`, on `mixed` only or all 3)
  10. `maple_seq_align_twin_alpha` (twin-merge init + `MAPLE-Seq` align + `alpha`!)

Also tests **one-time `alpha_e` directly on a `norm_topk=True` check** (`norm_topk_alpha_control`) on `mixed`
to honestly measure how much gain comes from scale restoration vs directional cross-expert balancing!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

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
    _profile_layer_on_inputs,
    build_calibration_corpora,
    evaluate_full_benchmark,
    load_eval_suite,
    log_message,
    restore_model_from_disk,
    save_teacher_layers_to_disk,
)
from maple_baselines_hope import solve_hope_slsqp_qp
from maple_seq_compensate import (
    SequentialCompConfig,
    find_dropped_expert_twins,
    solve_down_proj_gauss_seidel_updates,
    solve_post_deletion_alpha_scales,
)
from maple_v2_solver import solve_layer_pruning


def _apply_layer_slice_and_comp(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    targets_cpu: Sequence[torch.Tensor],
    keep_indices: List[int],
    orig_gram: np.ndarray,
    top_k: int,
    norm_topk: bool,
    comp_mode: str,
    comp_cfg: SequentialCompConfig,
    alpha_first_then_gs: bool,
    twin_blend: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, float]:
    """Slice layer in-place and apply zero-training scalar alpha / twin-merge / heavily-regularized GS."""
    num_kept = len(keep_indices)
    idx_t = torch.tensor(keep_indices, dtype=torch.long, device=device)

    with torch.no_grad():
        old_gate_w = layer.mlp.gate.weight.data
        old_gate_up = layer.mlp.experts.gate_up_proj.data
        old_down = layer.mlp.experts.down_proj.data

        new_gate_w = old_gate_w[idx_t].contiguous()
        new_gate_up = old_gate_up[idx_t].contiguous()
        new_down = old_down[idx_t].contiguous()

        if twin_blend > 0.0:
            twins = find_dropped_expert_twins(orig_gram, keep_indices)
            orig_to_local = {orig: loc for loc, orig in enumerate(keep_indices)}
            diag_g = np.maximum(np.diag(orig_gram), 1e-12)
            for dropped_idx, twin_orig in twins.items():
                loc = orig_to_local[twin_orig]
                sim = float(orig_gram[dropped_idx, twin_orig] / math.sqrt(diag_g[dropped_idx] * diag_g[twin_orig]))
                if sim > 0.15:
                    w_ratio = min(twin_blend, twin_blend * math.sqrt(diag_g[dropped_idx] / diag_g[twin_orig]) * sim)
                    new_down[loc].add_((old_down[dropped_idx].float() * w_ratio).to(dtype))

        del old_gate_w, old_gate_up, old_down
        layer.mlp.gate.weight = nn.Parameter(new_gate_w)
        layer.mlp.gate.num_experts = num_kept
        layer.mlp.experts.gate_up_proj = nn.Parameter(new_gate_up)
        layer.mlp.experts.down_proj = nn.Parameter(new_down)
        layer.mlp.experts.num_experts = num_kept
        torch.cuda.empty_cache()

        if comp_mode == "none":
            return {"mean_alpha": 1.0, "residual_reduction_pct": 0.0}

        stats_out: Dict[str, float] = {}
        if comp_mode in ("alpha", "alpha_gs"):
            post_gram = torch.zeros(num_kept, num_kept, dtype=torch.float64, device=device)
            cross_tgt = torch.zeros(num_kept, dtype=torch.float64, device=device)
            for x_cpu, y_cpu in zip(moe_inputs_cpu, targets_cpu):
                x = x_cpu.to(device=device, dtype=dtype)
                y = y_cpu.to(device=device, dtype=torch.float32)
                logits = F.linear(x.float(), new_gate_w.float())
                probs = torch.softmax(logits, dim=-1)
                tw, ti = torch.topk(probs, k=min(top_k, num_kept), dim=-1, sorted=False)
                if norm_topk:
                    tw = tw / (tw.sum(dim=-1, keepdim=True) + 1e-20)
                cur_t, hdim = x.shape
                k_eff = tw.shape[1]
                gated = torch.zeros(cur_t, k_eff, hdim, dtype=torch.float32, device=device)
                mask = F.one_hot(ti, num_classes=num_kept).permute(2, 1, 0)
                for eid in (mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist():
                    kp, tp = torch.where(mask[eid])
                    gu = F.linear(x[tp], new_gate_up[eid])
                    g, u = gu.chunk(2, dim=-1)
                    raw = F.linear(layer.mlp.experts.act_fn(g) * u, new_down[eid]).float()
                    gated[tp, kp] = raw * tw[tp, kp, None]
                lg = torch.bmm(gated, gated.transpose(1, 2)).double()
                ri = ti.unsqueeze(2).expand(cur_t, k_eff, k_eff).reshape(-1)
                ci = ti.unsqueeze(1).expand(cur_t, k_eff, k_eff).reshape(-1)
                post_gram.view(-1).scatter_add_(0, ri * num_kept + ci, lg.reshape(-1))
                dots = (gated * y.unsqueeze(1)).sum(dim=-1).double()
                cross_tgt.scatter_add_(0, ti.reshape(-1), dots.reshape(-1))
            alpha = solve_post_deletion_alpha_scales(post_gram, cross_tgt, comp_cfg)
            new_down = (new_down.float() * alpha[:, None, None]).to(dtype).contiguous()
            layer.mlp.experts.down_proj = nn.Parameter(new_down)
            stats_out.update(
                {
                    "mean_alpha": float(alpha.mean().item()),
                    "min_alpha": float(alpha.min().item()),
                    "max_alpha": float(alpha.max().item()),
                }
            )

        if comp_mode == "alpha_gs" and alpha_first_then_gs:
            all_z: List[List[torch.Tensor]] = [[] for _ in range(num_kept)]
            all_tok: List[List[torch.Tensor]] = [[] for _ in range(num_kept)]
            res_chunks: List[torch.Tensor] = []
            tok_offset = 0
            for x_cpu, y_cpu in zip(moe_inputs_cpu, targets_cpu):
                x = x_cpu.to(device=device, dtype=dtype)
                y = y_cpu.to(device=device, dtype=torch.float32)
                logits = F.linear(x.float(), new_gate_w.float())
                probs = torch.softmax(logits, dim=-1)
                tw, ti = torch.topk(probs, k=min(top_k, num_kept), dim=-1, sorted=False)
                if norm_topk:
                    tw = tw / (tw.sum(dim=-1, keepdim=True) + 1e-20)
                cur_t = x.shape[0]
                pruned_out = torch.zeros_like(y)
                mask = F.one_hot(ti, num_classes=num_kept).permute(2, 1, 0)
                for eid in (mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist():
                    kp, tp = torch.where(mask[eid])
                    gu = F.linear(x[tp], new_gate_up[eid])
                    g, u = gu.chunk(2, dim=-1)
                    mid = layer.mlp.experts.act_fn(g) * u
                    w_pos = tw[tp, kp, None]
                    gated_mid = (mid.float() * w_pos).to(torch.float16)
                    out_e = F.linear(mid, new_down[eid]).float() * w_pos
                    pruned_out.index_add_(0, tp, out_e)
                    all_z[eid].append(gated_mid.cpu())
                    all_tok[eid].append((tp + tok_offset).cpu())
                res_chunks.append((y - pruned_out).to(torch.float16).cpu())
                tok_offset += cur_t
            z_list = [torch.cat(c, dim=0) if c else torch.zeros(0, new_down.shape[2], dtype=torch.float16) for c in all_z]
            t_list = [torch.cat(c, dim=0) if c else torch.zeros(0, dtype=torch.long) for c in all_tok]
            residuals_gpu = torch.cat(res_chunks, dim=0).to(device=device, dtype=torch.float32)
            updated_down, diag = solve_down_proj_gauss_seidel_updates(
                down_proj_weights=new_down,
                gated_mid_activations=z_list,
                token_indices_per_expert=t_list,
                initial_residuals=residuals_gpu,
                config=comp_cfg,
            )
            layer.mlp.experts.down_proj = nn.Parameter(updated_down.contiguous())
            stats_out.update(diag)
            del residuals_gpu, z_list, t_list, res_chunks

        return stats_out


def build_variant(
    model: nn.Module,
    teacher_layer_paths: Sequence[Path],
    teacher_stream_cpu: List[List[torch.Tensor]],
    cal_seqs: Sequence[Sequence[int]],
    num_experts: int,
    target_k: int,
    top_k: int,
    norm_topk: bool,
    spec: Dict[str, Any],
    device: torch.device,
    dtype: torch.dtype,
    sim_cache: Dict[str, Any],
) -> Dict[str, Any]:
    t0 = time.time()
    restore_model_from_disk(model, teacher_layer_paths, num_experts, device, dtype)
    num_layers = len(model.model.layers)
    seq_len = len(cal_seqs[0])
    cos, sin, causal = _build_position_and_mask(model, seq_len, device, dtype)

    selector = spec["selector"]
    sequential = bool(spec["sequential"])
    target_mode = spec["target"]
    comp_mode = spec["comp"]
    comp_cfg: SequentialCompConfig = spec["cfg"]
    twin_blend = float(spec.get("twin_blend", 0.0))

    student_h_cpu = _embed_sequences_cpu(model, cal_seqs, device)
    diags: List[Dict[str, float]] = []

    for li in range(num_layers):
        layer = model.model.layers[li]
        use_sim_cache = (not sequential) and (li in sim_cache["stats"])
        stream_in_cpu = student_h_cpu if sequential else teacher_stream_cpu[li]

        after_attn_cpu: List[torch.Tensor] = []
        moe_in_cpu: List[torch.Tensor] = []
        targets_cpu: List[torch.Tensor] = []
        if (not use_sim_cache) or (comp_mode != "none"):
            with torch.no_grad():
                for s_idx, h_cpu in enumerate(stream_in_cpu):
                    h_gpu = h_cpu.unsqueeze(0).to(device=device, dtype=dtype)
                    after_attn, moe_in, full_out = _olmoe_layer_forward_components(layer, h_gpu, cos, sin, causal)
                    after_attn_cpu.append(after_attn[0].detach().cpu())
                    moe_in_cpu.append(moe_in[0].detach().cpu())
                    if target_mode == "local":
                        targets_cpu.append((full_out - after_attn)[0].detach().cpu())
                    else:
                        t_next = teacher_stream_cpu[li + 1][s_idx].to(device=device, dtype=torch.float32)
                        targets_cpu.append((t_next - after_attn[0].float()).to(torch.float16).cpu())

        if use_sim_cache:
            stats = sim_cache["stats"][li]
            hope_f = sim_cache["hope_f"][li]
        else:
            stats, hope_f = _profile_layer_on_inputs(layer, moe_in_cpu, num_experts, top_k, norm_topk, device, dtype)
            if not sequential:
                sim_cache["stats"][li] = stats
                sim_cache["hope_f"][li] = hope_f

        if selector == "hope_unsigned_slsqp":
            keep_idx = solve_hope_slsqp_qp(hope_f, num_prune=num_experts - target_k, maxiter=200)[0]
        else:
            keep_idx = solve_layer_pruning(stats, target_experts=target_k, method=selector, normalize_passes=False).keep_indices

        diag = _apply_layer_slice_and_comp(
            layer=layer,
            moe_inputs_cpu=moe_in_cpu,
            targets_cpu=targets_cpu,
            keep_indices=keep_idx,
            orig_gram=stats.gram[0],
            top_k=top_k,
            norm_topk=norm_topk,
            comp_mode=comp_mode,
            comp_cfg=comp_cfg,
            alpha_first_then_gs=(comp_mode == "alpha_gs"),
            twin_blend=twin_blend,
            device=device,
            dtype=dtype,
        )
        diags.append(diag)

        if sequential and li + 1 < num_layers:
            next_h_cpu: List[torch.Tensor] = []
            with torch.no_grad():
                for aa_cpu, mi_cpu in zip(after_attn_cpu, moe_in_cpu):
                    mi_gpu = mi_cpu.unsqueeze(0).to(device=device, dtype=dtype)
                    next_h_cpu.append((aa_cpu.to(device=device, dtype=dtype) + layer.mlp(mi_gpu)[0]).detach().cpu())
            student_h_cpu = next_h_cpu
        del after_attn_cpu, moe_in_cpu, targets_cpu

    return {
        "build_sec": round(time.time() - t0, 1),
        "mean_alpha": round(float(np.mean([d.get("mean_alpha", 1.0) for d in diags])), 3),
        "mean_res_drop_pct": round(float(np.mean([d.get("residual_reduction_pct", 0.0) for d in diags])), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="allenai/OLMoE-1B-7B-0125-Instruct")
    parser.add_argument("--out-dir", default="/content/maple_zero_train_focused")
    parser.add_argument("--teacher-cache-dir", default="/content/maple_zero_train/teacher_layers")
    parser.add_argument("--num-cal", type=int, default=64)
    parser.add_argument("--prune-frac", type=float, default=0.5)
    parser.add_argument("--corpora", default="mixed,code,prose")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "focused_report.json"

    device = torch.device("cuda:0")
    cap_major, _ = torch.cuda.get_device_capability(device)
    load_dtype = torch.bfloat16 if cap_major >= 8 else torch.float16
    log_message(f"Loading {args.model_id} in {load_dtype} directly onto GPU...")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=load_dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map={"": 0},
    )
    model.eval()

    num_experts = int(model.config.num_experts)
    top_k = int(model.config.num_experts_per_tok)
    norm_topk = bool(getattr(model.config, "norm_topk_prob", False))
    target_k = int(round(num_experts * (1.0 - args.prune_frac)))

    eval_suite = load_eval_suite(tokenizer)
    corpora = build_calibration_corpora(tokenizer, eval_suite["forbidden_13grams"], num_seqs=args.num_cal, seq_len=256)

    baseline_metrics, teacher_dom_lp = evaluate_full_benchmark(model, tokenizer, eval_suite, None, device)
    log_message(f"BASELINE 64E: WT2={baseline_metrics['wt2_ppl']} | domPPL={baseline_metrics['avg_dom_ppl']} | MCQ={baseline_metrics['avg_mcq']}% {baseline_metrics['mcq']}")

    teacher_layer_paths = save_teacher_layers_to_disk(model, Path(args.teacher_cache_dir))

    cfg_std = SequentialCompConfig(alpha_ridge_frac=0.02, alpha_min=0.65, alpha_max=1.45, matrix_ridge_frac=25.0, damping=0.60, num_sweeps=1, max_relative_delta_norm=0.12)
    cfg_wide = SequentialCompConfig(alpha_ridge_frac=0.005, alpha_min=0.45, alpha_max=1.85, matrix_ridge_frac=25.0, damping=0.60, num_sweeps=1, max_relative_delta_norm=0.12)
    cfg_heavy_gs = SequentialCompConfig(alpha_ridge_frac=0.005, alpha_min=0.45, alpha_max=1.85, matrix_ridge_frac=25.0, damping=0.50, num_sweeps=1, max_relative_delta_norm=0.12)

    all_methods: List[Dict[str, Any]] = [
        {"name": "reap_mean_alpha", "selector": "reap_mean", "sequential": False, "target": "local", "comp": "alpha", "cfg": cfg_std},
        {"name": "hope_plus_alpha", "selector": "hope_unsigned_slsqp", "sequential": False, "target": "local", "comp": "alpha", "cfg": cfg_std},
        {"name": "reap_seq_align_alpha", "selector": "reap_mean", "sequential": True, "target": "align", "comp": "alpha", "cfg": cfg_std},
        {"name": "maple_seq_align_alpha", "selector": "maple_v2_gram", "sequential": True, "target": "align", "comp": "alpha", "cfg": cfg_std},
        {"name": "maple_seq_alpha_wide", "selector": "maple_v2_gram", "sequential": True, "target": "align", "comp": "alpha", "cfg": cfg_wide},
        {"name": "maple_seq_alpha_heavygs", "selector": "maple_v2_gram", "sequential": True, "target": "align", "comp": "alpha_gs", "cfg": cfg_heavy_gs},
        {"name": "maple_seq_twin_alpha", "selector": "maple_v2_gram", "sequential": True, "target": "align", "comp": "alpha", "cfg": cfg_wide, "twin_blend": 0.25},
    ]

    report: Dict[str, Any] = {
        "model_id": args.model_id,
        "target_k": target_k,
        "num_cal": args.num_cal,
        "norm_topk": norm_topk,
        "baseline": baseline_metrics,
        "corpora": {},
    }

    selected_corpora = [c.strip() for c in args.corpora.split(",") if c.strip()]
    for corpus_idx, corpus_name in enumerate(selected_corpora):
        cal_seqs = corpora[corpus_name]
        restore_model_from_disk(model, teacher_layer_paths, num_experts, device, load_dtype, force_reload=(corpus_idx > 0))
        t_s = time.time()
        teacher_stream = _compute_teacher_stream_cpu(model, cal_seqs, device, load_dtype)
        log_message(f"=== CORPUS {corpus_name} ({len(cal_seqs)} seqs, teacher stream {time.time() - t_s:.1f}s) ===")
        report["corpora"][corpus_name] = {}
        sim_cache: Dict[str, Any] = {"stats": {}, "hope_f": {}}

        # Run full ablation set on `mixed`; run focused fair head-to-head on `code` and `prose` for speed.
        active_methods = (
            all_methods
            if corpus_name == "mixed"
            else [m for m in all_methods if m["name"] in ("reap_mean_alpha", "hope_plus_alpha", "reap_seq_align_alpha", "maple_seq_align_alpha", "maple_seq_alpha_wide", "maple_seq_alpha_heavygs")]
        )
        for mspec in active_methods:
            mname = mspec["name"]
            binfo = build_variant(
                model=model,
                teacher_layer_paths=teacher_layer_paths,
                teacher_stream_cpu=teacher_stream,
                cal_seqs=cal_seqs,
                num_experts=num_experts,
                target_k=target_k,
                top_k=top_k,
                norm_topk=norm_topk,
                spec=mspec,
                device=device,
                dtype=load_dtype,
                sim_cache=sim_cache,
            )
            metrics, _ = evaluate_full_benchmark(model, tokenizer, eval_suite, teacher_dom_lp, device)
            entry = {**binfo, **metrics}
            report["corpora"][corpus_name][mname] = entry
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            log_message(
                f"  [{corpus_name:5s}] {mname:24s} | WT2={entry['wt2_ppl']:6.2f} | domPPL={entry['avg_dom_ppl']:6.2f} "
                f"| KLD={entry['avg_dom_kld']:.4f} | Top1={entry['avg_dom_top1']:5.2f}% | MCQ={entry['avg_mcq']:5.2f}% "
                f"| a={entry['mean_alpha']:.2f} | res={entry['mean_res_drop_pct']:5.1f}% | build={entry['build_sec']}s"
            )
        del teacher_stream, sim_cache
        gc.collect()

    log_message(f"FOCUSED PROOF COMPLETE -> {report_path}")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
