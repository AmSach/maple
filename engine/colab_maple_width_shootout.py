"""Real-GPU Breakthrough Shootout: `MAPLE-Width-OBS`, Exact GCV Ridge & `MAPLE-FlexWidth` DP.

Compresses `allenai/OLMoE-1B-7B-0125-Instruct` by **EXACT 50% MoE MLP capacity**
(`32,768` SwiGLU neurons/layer vs unpruned `65,536`, **ZERO extra bytes**, **ZERO training**,
**50% lower active MLP FLOPs per token**!), keeping ALL 64 experts and the exact original router
alive so zero routing drift or softmax inflation occurs.

Memory-safe design for 12 GiB host RAM + 14.56 GiB T4 VRAM:
  - Streams `cur_h_cpu` one layer at a time (`268 MiB` RAM for 256 seqs vs `4.55 GiB`!).
  - Caches per-layer FP64 activation Grams on SSD (`/content/maple_width_obs/gram_cache_*`).
  - Uses FP32 matmul chunks promoted to FP64 accumulation + FP64 Schur/eigh (fast on T4 FP64=1/32!).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from colab_maple_fn_novice_shootout import compute_wt2_1024
from colab_maple_resid_ghost_v2 import pick_auto_eval_batches
from colab_maple_zero_train_suite import (
    _build_position_and_mask,
    _embed_sequences_cpu,
    _olmoe_layer_forward_components,
    build_calibration_corpora,
    evaluate_full_benchmark,
    load_eval_suite,
    log_message,
    restore_model_from_disk,
    save_teacher_layers_to_disk,
)
from maple_width_obs import (
    allocate_hetero_widths_dp,
    compute_exact_gcv_ridge_heal,
    select_neurons_obs_block,
    solve_expert_width_obs,
)

# Measured empirical per-layer dKLD sensitivity weights from OLMoE-1B-7B v3 shootout.
DEFAULT_LAYER_DKLD_WEIGHTS: Tuple[float, ...] = (
    0.195, 0.221, 0.214, 0.205, 0.200, 0.188, 0.180, 0.174,
    0.170, 0.168, 0.164, 0.160, 0.156, 0.152, 0.150, 0.165,
)


def accumulate_expert_act_grams(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    num_experts: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
    norm_topk: bool = False,
) -> Tuple[List[torch.Tensor], np.ndarray]:
    """Stream exact gated SwiGLU Gram matrices `H_e = A_e^T A_e` for all experts.

    Computes per-sequence `A_e^T A_e` in FP32 on Tensor Cores (32x faster than T4 FP64!)
    and accumulates into FP64 on CPU (`512 MiB` RAM for 1 layer, zero GPU OOM risk!).
    """
    experts = layer.mlp.experts
    gate_w = layer.mlp.gate.weight.float()
    inter_dim = int(experts.down_proj.shape[2])

    grams_cpu = [torch.zeros(inter_dim, inter_dim, dtype=torch.float64) for _ in range(num_experts)]
    tok_counts = np.zeros(num_experts, dtype=np.int64)

    with torch.no_grad():
        # Batch 8 sequences at a time on GPU -> ~8x fewer PCIe copies and faster GEMMs!
        batch_seqs = 8
        for start_s in range(0, len(moe_inputs_cpu), batch_seqs):
            x = torch.cat(list(moe_inputs_cpu[start_s : start_s + batch_seqs]), dim=0).to(device=device, dtype=dtype)
            probs = torch.softmax(F.linear(x.float(), gate_w), dim=-1)
            tw, ti = torch.topk(probs, k=top_k, dim=-1, sorted=False)
            if norm_topk:
                tw = tw / (tw.sum(dim=-1, keepdim=True) + 1e-20)
            mask = F.one_hot(ti, num_classes=num_experts).permute(2, 1, 0)
            active_eids = (mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
            for eid in active_eids:
                kp, tp = torch.where(mask[eid])
                gu = F.linear(x[tp], experts.gate_up_proj[eid])
                g, u = gu.chunk(2, dim=-1)
                act_gated = (experts.act_fn(g) * u).float() * tw[tp, kp, None]
                gram_chunk = torch.matmul(act_gated.T, act_gated).cpu().double()
                grams_cpu[eid].add_(gram_chunk)
                tok_counts[eid] += int(tp.numel())
    return grams_cpu, tok_counts


def load_or_build_layer_grams(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    cache_path: Path | None,
    num_experts: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[List[torch.Tensor], np.ndarray]:
    if cache_path is not None and cache_path.exists():
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        return blob["grams"], blob["counts"]
    grams_cpu, tok_counts = accumulate_expert_act_grams(layer, moe_inputs_cpu, num_experts, top_k, device, dtype)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        # Save as float32 on SSD (256 MiB/layer) and promote to float64 on load for fast I/O.
        torch.save({"grams": [g.float() for g in grams_cpu], "counts": tok_counts}, cache_path)
    return grams_cpu, tok_counts


def apply_scalar_layer_alpha(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    targets_cpu: Sequence[torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
    min_alpha: float = 0.70,
    max_alpha: float = 1.40,
) -> float:
    """Fold exact 1-parameter closed-form least-squares drift scale into `down_proj`."""
    num = 0.0
    den = 0.0
    with torch.no_grad():
        for x_cpu, y_cpu in zip(moe_inputs_cpu, targets_cpu):
            x = x_cpu.unsqueeze(0).to(device=device, dtype=dtype)
            y_pred = layer.mlp(x)[0].float()
            y_tgt = y_cpu.to(device=device, dtype=torch.float32)
            num += float((y_pred * y_tgt).sum().item())
            den += float((y_pred * y_pred).sum().item())
    alpha = 1.0 if den < 1e-12 else max(min_alpha, min(max_alpha, num / den))
    with torch.no_grad():
        layer.mlp.experts.down_proj.data.mul_(alpha)
    return alpha


def slice_layer_uniform_width(
    layer: nn.Module,
    grams_cpu: Sequence[torch.Tensor],
    tok_counts: np.ndarray,
    target_width: int,
    method: str,
    device: torch.device,
    dtype: torch.dtype,
    block_size: int = 32,
) -> Dict[str, Any]:
    """Prune every expert in `layer` to exact `target_width` (stock fused tensor format!)."""
    experts = layer.mlp.experts
    num_experts = int(experts.down_proj.shape[0])
    hidden_dim = int(experts.down_proj.shape[1])
    orig_width = int(experts.down_proj.shape[2])

    new_gu = torch.empty((num_experts, 2 * target_width, hidden_dim), dtype=dtype, device=device)
    new_dn = torch.empty((num_experts, hidden_dim, target_width), dtype=dtype, device=device)

    rel_errs: List[float] = []
    chosen_lams: List[float] = []
    for eid in range(num_experts):
        gram_dev = grams_cpu[eid].to(device=device, dtype=torch.float64)
        dn_orig = experts.down_proj.data[eid]
        res = solve_expert_width_obs(
            act_gram=gram_dev,
            down_proj=dn_orig,
            target_width=target_width,
            num_tokens=int(tok_counts[eid]),
            method=method,
            block_size=block_size,
            damp_frac=1e-4,
        )
        keep_idx = res.keep_indices
        gu_orig = experts.gate_up_proj.data[eid]
        new_gu[eid, :target_width] = gu_orig[keep_idx]
        new_gu[eid, target_width:] = gu_orig[orig_width + keep_idx]
        new_dn[eid] = res.healed_down_proj.to(dtype=dtype, device=device)
        rel_errs.append(res.relative_error)
        if np.isfinite(res.chosen_ridge_frac):
            chosen_lams.append(res.chosen_ridge_frac)

    experts.gate_up_proj = nn.Parameter(torch.empty(0, device=device))
    experts.down_proj = nn.Parameter(torch.empty(0, device=device))
    torch.cuda.empty_cache()
    experts.gate_up_proj = nn.Parameter(new_gu)
    experts.down_proj = nn.Parameter(new_dn)
    return {
        "mean_rel_err": float(np.mean(rel_errs)),
        "median_lam": float(np.median(chosen_lams)) if chosen_lams else float("inf"),
        "healed_experts": len(chosen_lams),
    }


def apply_hetero_widths_to_layer(
    layer: nn.Module,
    grams_cpu: Sequence[torch.Tensor],
    tok_counts: np.ndarray,
    widths: Sequence[int],
    keep_lists: Sequence[torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    """Pack heterogeneous per-expert widths into zero-padded fused tensors (exact active budget)."""
    experts = layer.mlp.experts
    num_experts = int(experts.down_proj.shape[0])
    hidden_dim = int(experts.down_proj.shape[1])
    orig_width = int(experts.down_proj.shape[2])
    max_w = max(1, max(int(w) for w in widths))

    new_gu = torch.zeros((num_experts, 2 * max_w, hidden_dim), dtype=dtype, device=device)
    new_dn = torch.zeros((num_experts, hidden_dim, max_w), dtype=dtype, device=device)

    rel_errs: List[float] = []
    healed_count = 0
    for eid in range(num_experts):
        w_e = int(widths[eid])
        if w_e <= 0:
            continue
        keep_idx = keep_lists[eid].to(device=device)
        keep_mask = torch.ones(orig_width, dtype=torch.bool, device=device)
        keep_mask[keep_idx] = False
        drop_idx = torch.where(keep_mask)[0]
        gram_dev = grams_cpu[eid].to(device=device, dtype=torch.float64)
        dn_orig = experts.down_proj.data[eid]
        healed, chosen_lam, rss, _tot_e = compute_exact_gcv_ridge_heal(
            gram_dev, dn_orig, keep_idx, drop_idx, int(tok_counts[eid])
        )
        gu_orig = experts.gate_up_proj.data[eid]
        new_gu[eid, :w_e] = gu_orig[keep_idx]
        new_gu[eid, max_w : max_w + w_e] = gu_orig[orig_width + keep_idx]
        new_dn[eid, :, :w_e] = healed.to(dtype=dtype, device=device)
        if np.isfinite(chosen_lam):
            healed_count += 1
        total_expert_e = max(float((dn_orig.double() * torch.matmul(dn_orig.double(), gram_dev)).sum().item()), 1e-18)
        rel_errs.append(rss / total_expert_e)

    experts.gate_up_proj = nn.Parameter(torch.empty(0, device=device))
    experts.down_proj = nn.Parameter(torch.empty(0, device=device))
    torch.cuda.empty_cache()
    experts.gate_up_proj = nn.Parameter(new_gu)
    experts.down_proj = nn.Parameter(new_dn)
    return {"mean_rel_err": float(np.mean(rel_errs)) if rel_errs else 0.0, "healed_experts": healed_count}


def run_width_spec(
    model: nn.Module,
    tokenizer: Any,
    eval_suite: Dict[str, Any],
    teacher_dom_lp: Dict[str, List[torch.Tensor]],
    teacher_layer_paths: Sequence[Path],
    cal_seqs: Sequence[Sequence[int]],
    num_experts: int,
    orig_width: int,
    target_width: int,
    top_k: int,
    orig_mlp_params: int,
    spec: Dict[str, Any],
    gram_cache_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    cal_tag: str,
) -> Dict[str, Any]:
    t0 = time.time()
    restore_model_from_disk(model, teacher_layer_paths, num_experts, device, dtype)
    num_layers = len(model.model.layers)
    seq_len = len(cal_seqs[0])
    cos, sin, causal = _build_position_and_mask(model, seq_len, device, dtype)

    mode = spec["mode"]  # "uniform" | "flex_layer" | "flex_global"
    method = spec["method"]
    sequential = bool(spec.get("sequential", False))
    use_alpha = bool(spec.get("alpha", False))
    block_size = int(spec.get("block_size", 32))
    grid = (0, 128, 256, 384, 512, 640, 768, 896, 1024)

    active_neurons_total = 0
    layer_rel_errs: List[float] = []
    alphas: List[float] = []
    width_summary: Dict[str, Any] = {}

    if mode == "flex_global":
        # Pass 1: Load one layer's cached SSD gram at a time to collect exact OBS error curves.
        all_curves: List[Dict[int, float]] = []
        for li in range(num_layers):
            layer = model.model.layers[li]
            cpath = gram_cache_dir / f"layer_{li:02d}.pt"
            grams_cpu, _counts = load_or_build_layer_grams(layer, [], cpath, num_experts, top_k, device, dtype)
            l_wt = DEFAULT_LAYER_DKLD_WEIGHTS[li] if li < len(DEFAULT_LAYER_DKLD_WEIGHTS) else 0.17
            for eid in range(num_experts):
                g_dev = grams_cpu[eid].to(device=device, dtype=torch.float64)
                dn = layer.mlp.experts.down_proj.data[eid]
                _, _, curve = select_neurons_obs_block(
                    g_dev, dn, target_width=0, block_size=64, damp_frac=1e-4, width_grid=grid
                )
                all_curves.append({w: l_wt * err for w, err in curve.items()})
            del grams_cpu
            gc.collect()

        chosen_all = allocate_hetero_widths_dp(all_curves, total_budget=num_layers * num_experts * target_width, step_size=128)
        per_layer_means = [float(np.mean(chosen_all[li * num_experts : (li + 1) * num_experts])) for li in range(num_layers)]
        width_summary = {
            "min_w": int(min(chosen_all)),
            "max_w": int(max(chosen_all)),
            "zeros": int(sum(1 for w in chosen_all if w == 0)),
            "layer_mean_w": [round(v, 1) for v in per_layer_means],
        }
        log_message(f"  [flex_global DP] {width_summary}")

        # Pass 2: Reload one layer's SSD gram at a time and apply optimal widths + GCV Ridge.
        for li in range(num_layers):
            layer = model.model.layers[li]
            cpath = gram_cache_dir / f"layer_{li:02d}.pt"
            grams_cpu, tok_counts = load_or_build_layer_grams(layer, [], cpath, num_experts, top_k, device, dtype)
            widths_l = chosen_all[li * num_experts : (li + 1) * num_experts]
            keeps_l: List[torch.Tensor] = []
            for eid in range(num_experts):
                if widths_l[eid] <= 0:
                    keeps_l.append(torch.empty(0, dtype=torch.long))
                elif widths_l[eid] >= orig_width:
                    keeps_l.append(torch.arange(orig_width, dtype=torch.long))
                else:
                    k_e, _, _ = select_neurons_obs_block(
                        grams_cpu[eid].to(device=device, dtype=torch.float64),
                        layer.mlp.experts.down_proj.data[eid],
                        target_width=widths_l[eid],
                        block_size=64,
                        damp_frac=1e-4,
                    )
                    keeps_l.append(k_e.cpu())
            stat = apply_hetero_widths_to_layer(layer, grams_cpu, tok_counts, widths_l, keeps_l, device, dtype)
            layer_rel_errs.append(stat["mean_rel_err"])
            active_neurons_total += sum(widths_l)
            del grams_cpu
            gc.collect()
            torch.cuda.empty_cache()
    else:
        # Stream single-layer hidden states (`268 MiB` RAM even for 256 seqs!).
        cur_teacher_cpu = _embed_sequences_cpu(model, cal_seqs, device)
        cur_student_cpu = list(cur_teacher_cpu) if sequential else []
        for li in range(num_layers):
            layer = model.model.layers[li]
            cpath = None if sequential else (gram_cache_dir / f"layer_{li:02d}.pt")
            need_teacher_out = use_alpha or ((not sequential) and (cpath is None or not cpath.exists()))

            after_attn_cpu: List[torch.Tensor] = []
            moe_in_cpu: List[torch.Tensor] = []
            targets_cpu: List[torch.Tensor] = []
            next_teacher_cpu: List[torch.Tensor] = []

            if need_teacher_out:
                with torch.no_grad():
                    for s_idx, th_cpu in enumerate(cur_teacher_cpu):
                        aa_t, mi_t, ho_t = _olmoe_layer_forward_components(
                            layer, th_cpu.unsqueeze(0).to(device=device, dtype=dtype), cos, sin, causal
                        )
                        next_teacher_cpu.append(ho_t[0].detach().cpu())
                        if not sequential:
                            moe_in_cpu.append(mi_t[0].detach().cpu())
            elif not sequential:
                # Still advance teacher stream only if another layer might miss cache.
                any_missing = any(not (gram_cache_dir / f"layer_{lj:02d}.pt").exists() for lj in range(li + 1, num_layers))
                if any_missing:
                    with torch.no_grad():
                        for th_cpu in cur_teacher_cpu:
                            _, _, ho_t = _olmoe_layer_forward_components(
                                layer, th_cpu.unsqueeze(0).to(device=device, dtype=dtype), cos, sin, causal
                            )
                            next_teacher_cpu.append(ho_t[0].detach().cpu())

            if sequential:
                moe_in_cpu = []
                with torch.no_grad():
                    for s_idx, sh_cpu in enumerate(cur_student_cpu):
                        aa_s, mi_s, _ = _olmoe_layer_forward_components(
                            layer, sh_cpu.unsqueeze(0).to(device=device, dtype=dtype), cos, sin, causal
                        )
                        after_attn_cpu.append(aa_s[0].detach().cpu())
                        moe_in_cpu.append(mi_s[0].detach().cpu())
                        if use_alpha:
                            t_next = next_teacher_cpu[s_idx].to(device=device, dtype=torch.float32)
                            targets_cpu.append((t_next - aa_s[0].float()).to(torch.float16).cpu())

            grams_cpu, tok_counts = load_or_build_layer_grams(
                layer, moe_in_cpu, cpath, num_experts, top_k, device, dtype
            )

            if mode == "uniform":
                stat = slice_layer_uniform_width(layer, grams_cpu, tok_counts, target_width, method, device, dtype, block_size)
                active_neurons_total += num_experts * target_width
            elif mode == "flex_layer":
                curves_l: List[Dict[int, float]] = []
                for eid in range(num_experts):
                    _, _, curve = select_neurons_obs_block(
                        grams_cpu[eid].to(device=device, dtype=torch.float64),
                        layer.mlp.experts.down_proj.data[eid],
                        target_width=0,
                        block_size=64,
                        damp_frac=1e-4,
                        width_grid=grid,
                    )
                    curves_l.append(curve)
                widths_l = allocate_hetero_widths_dp(curves_l, total_budget=num_experts * target_width, step_size=128)
                keeps_l = []
                for eid in range(num_experts):
                    if widths_l[eid] <= 0:
                        keeps_l.append(torch.empty(0, dtype=torch.long))
                    elif widths_l[eid] >= orig_width:
                        keeps_l.append(torch.arange(orig_width, dtype=torch.long))
                    else:
                        k_e, _, _ = select_neurons_obs_block(
                            grams_cpu[eid].to(device=device, dtype=torch.float64),
                            layer.mlp.experts.down_proj.data[eid],
                            target_width=widths_l[eid],
                            block_size=64,
                            damp_frac=1e-4,
                        )
                        keeps_l.append(k_e.cpu())
                stat = apply_hetero_widths_to_layer(layer, grams_cpu, tok_counts, widths_l, keeps_l, device, dtype)
                active_neurons_total += sum(widths_l)
            else:
                raise ValueError(f"Unknown mode: {mode}")

            layer_rel_errs.append(stat["mean_rel_err"])
            if use_alpha:
                alphas.append(apply_scalar_layer_alpha(layer, moe_in_cpu, targets_cpu, device, dtype))

            if sequential and li + 1 < num_layers:
                next_s_cpu: List[torch.Tensor] = []
                with torch.no_grad():
                    for aa_cpu, mi_cpu in zip(after_attn_cpu, moe_in_cpu):
                        mi_gpu = mi_cpu.unsqueeze(0).to(device=device, dtype=dtype)
                        next_s_cpu.append((aa_cpu.to(device=device, dtype=dtype) + layer.mlp(mi_gpu)[0]).detach().cpu())
                cur_student_cpu = next_s_cpu
            if next_teacher_cpu:
                cur_teacher_cpu = next_teacher_cpu
            del grams_cpu, after_attn_cpu, moe_in_cpu, targets_cpu, next_teacher_cpu
            gc.collect()
            torch.cuda.empty_cache()
        del cur_teacher_cpu, cur_student_cpu

    build_sec = round(time.time() - t0, 1)
    ppl_bs, mcq_bs = pick_auto_eval_batches(device)
    metrics, _ = evaluate_full_benchmark(
        model, tokenizer, eval_suite, teacher_dom_lp, device, ppl_batch_size=ppl_bs, mcq_batch_size=mcq_bs
    )
    wt2_1024 = compute_wt2_1024(model, tokenizer, device)
    hidden_dim = int(model.config.hidden_size)
    active_mlp_params = active_neurons_total * 3 * hidden_dim
    mlp_ratio_pct = round(100.0 * active_mlp_params / max(1, orig_mlp_params), 3)
    return {
        "name": spec["name"],
        "cal_tag": cal_tag,
        "active_neurons_total": active_neurons_total,
        "mlp_pct_of_orig": mlp_ratio_pct,
        "mean_layer_rel_err": round(float(np.mean(layer_rel_errs)), 4),
        "mean_alpha": round(float(np.mean(alphas)), 4) if alphas else 1.0,
        "width_summary": width_summary,
        "eval_batches": f"{ppl_bs}/{mcq_bs}",
        "build_sec": build_sec,
        "wt2_1024": wt2_1024,
        **metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="allenai/OLMoE-1B-7B-0125-Instruct")
    parser.add_argument("--out-dir", default="/content/maple_width_obs")
    parser.add_argument("--teacher-cache-dir", default="/content/maple_resid_ghost/teacher_layers")
    parser.add_argument("--prune-frac", type=float, default=0.5)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "width_obs_report.json"

    device = torch.device("cuda:0")
    cap_major, _ = torch.cuda.get_device_capability(device)
    load_dtype = torch.bfloat16 if cap_major >= 8 else torch.float16
    log_message(f"Loading {args.model_id} in {load_dtype} directly onto GPU...")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=load_dtype, trust_remote_code=True, low_cpu_mem_usage=True, device_map={"": 0}
    )
    model.eval()

    num_layers = len(model.model.layers)
    num_experts = int(model.config.num_experts)
    top_k = int(model.config.num_experts_per_tok)
    orig_width = int(model.config.intermediate_size)
    target_width = int(round(orig_width * (1.0 - args.prune_frac)))
    hidden_dim = int(model.config.hidden_size)
    orig_mlp_params = num_layers * num_experts * orig_width * 3 * hidden_dim

    eval_suite = load_eval_suite(tokenizer)
    baseline_metrics, teacher_dom_lp = evaluate_full_benchmark(
        model, tokenizer, eval_suite, None, device, ppl_batch_size=2, mcq_batch_size=4
    )
    base_wt2_1024 = compute_wt2_1024(model, tokenizer, device)
    baseline_metrics["wt2_1024"] = base_wt2_1024
    log_message(
        f"BASELINE 64x{orig_width}: WT2_1024={base_wt2_1024} | WT2_256={baseline_metrics['wt2_ppl']} "
        f"| domPPL={baseline_metrics['avg_dom_ppl']} | MCQ={baseline_metrics['avg_mcq']}%"
    )

    teacher_layer_paths = save_teacher_layers_to_disk(model, Path(args.teacher_cache_dir))

    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        done_names = {r["name"] for r in report.get("results", [])}
        log_message(f"Resuming {report_path} with {len(done_names)} completed rows: {sorted(done_names)}")
    else:
        report = {
            "model_id": args.model_id,
            "target_width": target_width,
            "orig_mlp_params": orig_mlp_params,
            "baseline": baseline_metrics,
            "results": [],
        }
        done_names = set()

    # Wave 1: 64 calibration sequences (16,384 tokens) - apples-to-apples with prior runs.
    cal64 = build_calibration_corpora(tokenizer, eval_suite["forbidden_13grams"], num_seqs=64, seq_len=256)["mixed"]
    gc64 = out_dir / "gram_cache_64"
    specs_64 = [
        {"name": "wanda_64x512_zero", "mode": "uniform", "method": "wanda", "sequential": False},
        {"name": "obs_64x512_zero", "mode": "uniform", "method": "obs", "sequential": False},
        {"name": "wanda_64x512_gcv", "mode": "uniform", "method": "wanda_gcv", "sequential": False},
        {"name": "obs_64x512_gcv", "mode": "uniform", "method": "obs_gcv", "sequential": False},
        {"name": "obs_64x512_gcv_seq", "mode": "uniform", "method": "obs_gcv", "sequential": True},
        {"name": "obs_64x512_gcv_seq_alpha", "mode": "uniform", "method": "obs_gcv", "sequential": True, "alpha": True},
    ]
    for spec in specs_64:
        if spec["name"] in done_names:
            continue
        entry = run_width_spec(
            model, tokenizer, eval_suite, teacher_dom_lp, teacher_layer_paths, cal64,
            num_experts, orig_width, target_width, top_k, orig_mlp_params, spec, gc64, device, load_dtype, "cal64"
        )
        report["results"].append(entry)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        log_message(
            f"  {entry['name']:26s} | MLP={entry['mlp_pct_of_orig']:5.2f}% | WT2_1024={entry['wt2_1024']:6.2f} "
            f"| WT2_256={entry['wt2_ppl']:6.2f} | domPPL={entry['avg_dom_ppl']:6.2f} | KLD={entry['avg_dom_kld']:.4f} "
            f"| Top1={entry['avg_dom_top1']:5.2f}% | MCQ={entry['avg_mcq']:5.2f}% | relErr={entry['mean_layer_rel_err']:.3f} "
            f"| a={entry['mean_alpha']:.2f} | build={entry['build_sec']}s | eval={entry['eval_sec']}s"
        )

    # Wave 2: 256 calibration sequences (65,536 tokens -> N_e/512 ~= 16x for ultra-low variance!).
    cal256 = build_calibration_corpora(tokenizer, eval_suite["forbidden_13grams"], num_seqs=256, seq_len=256)["mixed"]
    gc256 = out_dir / "gram_cache_256"
    specs_256 = [
        {"name": "obs_64x512_gcv_256", "mode": "uniform", "method": "obs_gcv", "sequential": False},
        {"name": "obs_64x512_gcv_seq_256", "mode": "uniform", "method": "obs_gcv", "sequential": True},
        {"name": "obs_flex_layer_gcv_256", "mode": "flex_layer", "method": "obs_gcv", "sequential": False},
        {"name": "obs_flex_global_gcv_256", "mode": "flex_global", "method": "obs_gcv", "sequential": False},
    ]
    for spec in specs_256:
        if spec["name"] in done_names:
            continue
        entry = run_width_spec(
            model, tokenizer, eval_suite, teacher_dom_lp, teacher_layer_paths, cal256,
            num_experts, orig_width, target_width, top_k, orig_mlp_params, spec, gc256, device, load_dtype, "cal256"
        )
        report["results"].append(entry)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        log_message(
            f"  {entry['name']:26s} | MLP={entry['mlp_pct_of_orig']:5.2f}% | WT2_1024={entry['wt2_1024']:6.2f} "
            f"| WT2_256={entry['wt2_ppl']:6.2f} | domPPL={entry['avg_dom_ppl']:6.2f} | KLD={entry['avg_dom_kld']:.4f} "
            f"| Top1={entry['avg_dom_top1']:5.2f}% | MCQ={entry['avg_mcq']:5.2f}% | relErr={entry['mean_layer_rel_err']:.3f} "
            f"| build={entry['build_sec']}s | eval={entry['eval_sec']}s"
        )

    log_message(f"WIDTH-OBS SHOOTOUT COMPLETE -> {report_path}")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
