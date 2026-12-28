"""Wave 3 Breakthrough Shootout: `262k` Clean `C4` + `DiagScale` + `CrossSeq-CV` + `WeightPrior` + `FlexWidth` + `32E` Fair Comparison.

Tests every root-cause fix uncovered in Wave 1/2 (`OOF R^2 = 0.0761` linear ceiling +
`GCV` i.i.d. overfitting `relErr=0.094 -> WT2_256=49.00` + `cal64` prose scarcity):
  1. `wanda_64x512_c4_zero`          : `64x512` on 131k-tok clean `C4` (no heal)
  2. `wanda_64x512_c4_diag`          : + `MAPLE-DiagScale` (512 scalars/expert, 2,048x lower var!)
  3. `wanda_64x512_c4_cvridge`       : + 2-fold `CrossSeq-CV` `down_proj` Ridge (zero i.i.d. leak!)
  4. `wanda_64x512_c4_cvridge_alpha` : + exact 1-scalar per-layer drift `alpha`
  5. `wanda_wp_64x512_c4_cvridge`    : + `WeightPrior` (protects rare unobserved factual neurons!)
  6. `wanda_out_64x512_c4_cvridge`   : + `OutlierProtect` (keeps top-64 L_inf spike neurons/expert!)
  7. `wanda_flex_global_c4_cvridge`  : + cross-layer `dKLD`-weighted `FlexWidth` DP (`sum = 524,288`!)
  8. `wanda_64x512_c4_seq_cv_alpha`  : FULL sequential pruned-stream + `CrossSeq-CV` + `alpha`!
  9. `maple_32x1024_c4_seq_alpha`    : Fair Track B `32x1024` baseline on EXACT same `C4` corpus!
 10. `maple_32x1024_c4_seq_diag`     : Track B `32x1024` + `MAPLE-DiagScale` (`1024` scalars/expert)!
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

from colab_maple_fn_novice_shootout import _apply_alpha_inplace, _slice_keep_experts_inplace, compute_wt2_1024
from colab_maple_resid_ghost_v2 import pick_auto_eval_batches
from colab_maple_width_shootout import DEFAULT_LAYER_DKLD_WEIGHTS, apply_scalar_layer_alpha
from colab_maple_zero_train_suite import (
    _build_position_and_mask,
    _is_decontaminated,
    _olmoe_layer_forward_components,
    _profile_layer_on_inputs,
    evaluate_full_benchmark,
    load_eval_suite,
    log_message,
    restore_model_from_disk,
    save_teacher_layers_to_disk,
)
from maple_lowvar_heal import fit_down_proj_cross_seq_cv_ridge, fit_per_neuron_diag_scale
from maple_seq_compensate import SequentialCompConfig
from maple_v2_solver import solve_layer_pruning
from maple_width_obs import allocate_hetero_widths_dp


def build_c4_calibration_sequences(
    tokenizer: Any,
    forbidden: set[tuple[str, ...]],
    num_seqs: int = 256,
    seq_len: int = 512,
) -> List[List[int]]:
    """Build decontaminated general web calibration sequences (`allenai/c4` streaming)."""
    from datasets import load_dataset

    ds = load_dataset("allenai/c4", "en", split="train", streaming=True)
    buf: List[int] = []
    wins: List[List[int]] = []
    eos_id = tokenizer.eos_token_id
    for row in ds:
        text = str(row.get("text", ""))
        if len(text) < 200 or not _is_decontaminated(text[:4000], forbidden):
            continue
        buf.extend(tokenizer.encode(text[:4000], add_special_tokens=False))
        if eos_id is not None:
            buf.append(int(eos_id))
        while len(buf) >= seq_len:
            wins.append(buf[:seq_len])
            buf = buf[seq_len:]
            if len(wins) >= num_seqs:
                return wins
    return wins


def accumulate_split_fold_stats(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    num_experts: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
    norm_topk: bool = False,
) -> Dict[str, Any]:
    """Stream exact fold-0 & fold-1 FP64 Grams + per-neuron L_inf max activation (1 pass!)."""
    experts = layer.mlp.experts
    gate_w = layer.mlp.gate.weight.float()
    inter_dim = int(experts.down_proj.shape[2])

    g0 = [torch.zeros(inter_dim, inter_dim, dtype=torch.float64) for _ in range(num_experts)]
    g1 = [torch.zeros(inter_dim, inter_dim, dtype=torch.float64) for _ in range(num_experts)]
    max_abs = [torch.zeros(inter_dim, dtype=torch.float32) for _ in range(num_experts)]
    counts = np.zeros((2, num_experts), dtype=np.int64)

    half = max(1, len(moe_inputs_cpu) // 2)
    batch_seqs = 8

    with torch.no_grad():
        for fold_id, fold_slice in ((0, moe_inputs_cpu[:half]), (1, moe_inputs_cpu[half:])):
            target_g = g0 if fold_id == 0 else g1
            for s_i in range(0, len(fold_slice), batch_seqs):
                x = torch.cat(list(fold_slice[s_i : s_i + batch_seqs]), dim=0).to(device=device, dtype=dtype)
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
                    target_g[eid].add_(torch.matmul(act_gated.T, act_gated).cpu().double())
                    cur_max = act_gated.abs().amax(dim=0).cpu()
                    max_abs[eid] = torch.maximum(max_abs[eid], cur_max)
                    counts[fold_id, eid] += int(tp.numel())

    return {"g0": g0, "g1": g1, "max_abs": max_abs, "counts": counts}


def select_neurons_scored(
    gram_full: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    max_abs_vec: torch.Tensor,
    target_width: int,
    scorer: str = "wanda",
    outlier_protect: int = 64,
    weight_prior_beta: float = 0.08,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select `target_width` SwiGLU neurons using Wanda, WeightPrior, or OutlierProtect."""
    orig_width = int(down_proj.shape[1])
    if target_width >= orig_width:
        return torch.arange(orig_width, device=down_proj.device), torch.empty(0, dtype=torch.long, device=down_proj.device)
    if target_width <= 0:
        return torch.empty(0, dtype=torch.long, device=down_proj.device), torch.arange(orig_width, device=down_proj.device)

    diag_h = torch.clamp(gram_full.diagonal().double(), min=0.0)
    col_norm_sq = down_proj.detach().double().pow(2).sum(dim=0)
    wanda_scores = diag_h * col_norm_sq

    if scorer == "wanda":
        keep_unsorted = torch.topk(wanda_scores, k=target_width, largest=True).indices
    elif scorer == "weight_prior":
        g_norm = gate_up_proj[:orig_width].detach().double().pow(2).sum(dim=1).sqrt()
        u_norm = gate_up_proj[orig_width:].detach().double().pow(2).sum(dim=1).sqrt()
        prior = g_norm * u_norm
        prior_scaled = prior * (float(diag_h.mean().item()) / max(float(prior.mean().item()), 1e-12))
        scores = (diag_h + weight_prior_beta * prior_scaled) * col_norm_sq
        keep_unsorted = torch.topk(scores, k=target_width, largest=True).indices
    elif scorer == "outlier_protect":
        n_out = min(outlier_protect, target_width)
        out_scores = max_abs_vec.to(device=down_proj.device, dtype=torch.float64).pow(2) * col_norm_sq
        out_keep = torch.topk(out_scores, k=n_out, largest=True).indices
        rem_scores = wanda_scores.clone()
        rem_scores[out_keep] = -1.0
        n_rem = target_width - n_out
        if n_rem > 0:
            rem_keep = torch.topk(rem_scores, k=n_rem, largest=True).indices
            keep_unsorted = torch.cat([out_keep, rem_keep], dim=0)
        else:
            keep_unsorted = out_keep
    else:
        raise ValueError(f"Unknown scorer: {scorer}")

    keep_idx = torch.sort(keep_unsorted).values
    keep_mask = torch.zeros(orig_width, dtype=torch.bool, device=down_proj.device)
    keep_mask[keep_idx] = True
    drop_idx = torch.where(~keep_mask)[0]
    return keep_idx, drop_idx


def _build_wanda_error_curve(
    gram_full: torch.Tensor,
    down_proj: torch.Tensor,
    grid: Sequence[int],
) -> Dict[int, float]:
    diag_h = torch.clamp(gram_full.diagonal().double(), min=0.0)
    col_norm_sq = down_proj.detach().double().pow(2).sum(dim=0)
    scores = torch.sort(diag_h * col_norm_sq, descending=True).values
    cum = torch.cat([torch.zeros(1, dtype=torch.float64, device=scores.device), torch.cumsum(scores, dim=0)])
    total = float(cum[-1].item())
    return {int(w): max(0.0, total - float(cum[min(int(w), int(scores.numel()))].item())) for w in grid}


def run_wave3_spec(
    model: nn.Module,
    tokenizer: Any,
    eval_suite: Dict[str, Any],
    teacher_dom_lp: Dict[str, List[torch.Tensor]],
    teacher_layer_paths: Sequence[Path],
    cal_seqs: Sequence[Sequence[int]],
    fold_cache_dir: Path,
    num_experts: int,
    orig_width: int,
    target_width: int,
    top_k: int,
    orig_mlp_params: int,
    spec: Dict[str, Any],
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    t0 = time.time()
    restore_model_from_disk(model, teacher_layer_paths, num_experts, device, dtype)
    num_layers = len(model.model.layers)
    hidden_dim = int(model.config.hidden_size)
    seq_len = len(cal_seqs[0])
    cos, sin, causal = _build_position_and_mask(model, seq_len, device, dtype)

    kind = spec["kind"]  # "width" | "flex_global" | "expert32"
    scorer = spec.get("scorer", "wanda")
    heal = spec.get("heal", "none")  # "none" | "diag" | "cvridge"
    use_alpha = bool(spec.get("alpha", False))
    sequential = bool(spec.get("sequential", False))
    grid = (0, 128, 256, 384, 512, 640, 768, 896, 1024)

    active_neurons = 0
    lams: List[float] = []
    alphas: List[float] = []
    width_summary: Dict[str, Any] = {}

    if kind == "flex_global":
        all_curves: List[Dict[int, float]] = []
        for li in range(num_layers):
            layer = model.model.layers[li]
            blob = torch.load(fold_cache_dir / f"layer_{li:02d}.pt", map_location="cpu", weights_only=False)
            l_wt = DEFAULT_LAYER_DKLD_WEIGHTS[li] if li < len(DEFAULT_LAYER_DKLD_WEIGHTS) else 0.17
            for eid in range(num_experts):
                g_full = (blob["g0"][eid].double() + blob["g1"][eid].double()).to(device=device)
                dn = layer.mlp.experts.down_proj.data[eid]
                c = _build_wanda_error_curve(g_full, dn, grid)
                all_curves.append({w: l_wt * err for w, err in c.items()})
            del blob

        chosen_all = allocate_hetero_widths_dp(all_curves, total_budget=num_layers * num_experts * target_width, step_size=128)
        per_layer_means = [round(float(np.mean(chosen_all[li * num_experts : (li + 1) * num_experts])), 1) for li in range(num_layers)]
        width_summary = {
            "min_w": int(min(chosen_all)),
            "max_w": int(max(chosen_all)),
            "zeros": int(sum(1 for w in chosen_all if w == 0)),
            "layer_mean_w": per_layer_means,
        }
        log_message(f"  [wave3 flex_global] {width_summary}")

        for li in range(num_layers):
            layer = model.model.layers[li]
            blob = torch.load(fold_cache_dir / f"layer_{li:02d}.pt", map_location="cpu", weights_only=False)
            widths_l = chosen_all[li * num_experts : (li + 1) * num_experts]
            max_w = max(1, max(widths_l))
            new_gu = torch.zeros((num_experts, 2 * max_w, hidden_dim), dtype=dtype, device=device)
            new_dn = torch.zeros((num_experts, hidden_dim, max_w), dtype=dtype, device=device)
            for eid in range(num_experts):
                w_e = int(widths_l[eid])
                if w_e <= 0:
                    continue
                g0_d = blob["g0"][eid].to(device=device, dtype=torch.float64)
                g1_d = blob["g1"][eid].to(device=device, dtype=torch.float64)
                g_full = g0_d + g1_d
                gu_e = layer.mlp.experts.gate_up_proj.data[eid]
                dn_e = layer.mlp.experts.down_proj.data[eid]
                k_e, d_e = select_neurons_scored(g_full, gu_e, dn_e, blob["max_abs"][eid], w_e, scorer=scorer)
                healed, lam_f, _oof = fit_down_proj_cross_seq_cv_ridge(g0_d, g1_d, dn_e, k_e, d_e)
                if np.isfinite(lam_f):
                    lams.append(lam_f)
                new_gu[eid, :w_e] = gu_e[k_e]
                new_gu[eid, max_w : max_w + w_e] = gu_e[orig_width + k_e]
                new_dn[eid, :, :w_e] = healed.to(dtype=dtype, device=device)
            layer.mlp.experts.gate_up_proj = nn.Parameter(torch.empty(0, device=device))
            layer.mlp.experts.down_proj = nn.Parameter(torch.empty(0, device=device))
            torch.cuda.empty_cache()
            layer.mlp.experts.gate_up_proj = nn.Parameter(new_gu)
            layer.mlp.experts.down_proj = nn.Parameter(new_dn)
            active_neurons += sum(widths_l)
            del blob
    else:
        # Use 64-seq subset for sequential forward passes / alpha calibration to stay super fast + low RAM.
        fast_seqs = list(cal_seqs[:64])
        cur_teacher_cpu: List[torch.Tensor] = []
        if use_alpha or sequential or kind == "expert32":
            with torch.no_grad():
                for seq in fast_seqs:
                    inp = torch.tensor([seq], dtype=torch.long, device=device)
                    cur_teacher_cpu.append(model.model.embed_tokens(inp)[0].detach().cpu())
        cur_student_cpu = list(cur_teacher_cpu) if sequential else []
        comp_cfg = SequentialCompConfig(alpha_ridge_frac=0.005, alpha_min=0.45, alpha_max=1.85)

        for li in range(num_layers):
            layer = model.model.layers[li]
            moe_in_fast: List[torch.Tensor] = []
            after_attn_fast: List[torch.Tensor] = []
            targets_fast: List[torch.Tensor] = []
            next_teacher_cpu: List[torch.Tensor] = []

            if cur_teacher_cpu:
                with torch.no_grad():
                    for th_cpu in cur_teacher_cpu:
                        aa_t, mi_t, ho_t = _olmoe_layer_forward_components(
                            layer, th_cpu.unsqueeze(0).to(device=device, dtype=dtype), cos, sin, causal
                        )
                        next_teacher_cpu.append(ho_t[0].detach().cpu())
                        if not sequential:
                            moe_in_fast.append(mi_t[0].detach().cpu())
                            targets_fast.append((ho_t[0] - aa_t[0]).to(torch.float16).cpu())
            if sequential:
                moe_in_fast = []
                targets_fast = []
                with torch.no_grad():
                    for s_idx, sh_cpu in enumerate(cur_student_cpu):
                        aa_s, mi_s, _ = _olmoe_layer_forward_components(
                            layer, sh_cpu.unsqueeze(0).to(device=device, dtype=dtype), cos, sin, causal
                        )
                        after_attn_fast.append(aa_s[0].detach().cpu())
                        moe_in_fast.append(mi_s[0].detach().cpu())
                        targets_fast.append((next_teacher_cpu[s_idx].to(device=device, dtype=torch.float32) - aa_s[0].float()).to(torch.float16).cpu())

            if kind == "expert32":
                # Track B apples-to-apples on EXACT same C4 data!
                stats_e, _ = _profile_layer_on_inputs(layer, moe_in_fast, num_experts, top_k, False, device, dtype)
                keep_idx = solve_layer_pruning(stats_e, target_experts=num_experts // 2, method="maple_v2_gram", normalize_passes=False).keep_indices
                idx_t = torch.tensor(keep_idx, dtype=torch.long, device=device)
                layer.mlp.gate.weight = nn.Parameter(layer.mlp.gate.weight.data[idx_t].contiguous())
                layer.mlp.gate.num_experts = num_experts // 2
                _slice_keep_experts_inplace(layer, keep_idx, device)
                if use_alpha:
                    _apply_alpha_inplace(layer, moe_in_fast, targets_fast, top_k, comp_cfg, device, dtype)
                if heal == "diag":
                    # Per-expert scalar rescale via 1-param closed-form fit inside kept experts.
                    blob_l = torch.load(fold_cache_dir / f"layer_{li:02d}.pt", map_location="cpu", weights_only=False)
                    keep_all_w = torch.arange(orig_width, dtype=torch.long, device=device)
                    for loc, orig_eid in enumerate(keep_idx):
                        g_full = (blob_l["g0"][orig_eid].double() + blob_l["g1"][orig_eid].double()).to(device=device)
                        dn_e = layer.mlp.experts.down_proj.data[loc]
                        scaled, _ms, _rm = fit_per_neuron_diag_scale(g_full, dn_e, keep_all_w, ridge_frac=0.1)
                        layer.mlp.experts.down_proj.data[loc] = scaled.to(dtype=dtype, device=device)
                    del blob_l
                active_neurons += (num_experts // 2) * orig_width
            else:
                if sequential:
                    # Sequential uses pruned-stream activations on fast_seqs (fold 0/1 inside layer).
                    blob_l = accumulate_split_fold_stats(layer, moe_in_fast, num_experts, top_k, device, dtype)
                else:
                    blob_l = torch.load(fold_cache_dir / f"layer_{li:02d}.pt", map_location="cpu", weights_only=False)

                new_gu = torch.empty((num_experts, 2 * target_width, hidden_dim), dtype=dtype, device=device)
                new_dn = torch.empty((num_experts, hidden_dim, target_width), dtype=dtype, device=device)
                for eid in range(num_experts):
                    g0_d = blob_l["g0"][eid].to(device=device, dtype=torch.float64)
                    g1_d = blob_l["g1"][eid].to(device=device, dtype=torch.float64)
                    g_full = g0_d + g1_d
                    gu_e = layer.mlp.experts.gate_up_proj.data[eid]
                    dn_e = layer.mlp.experts.down_proj.data[eid]
                    k_e, d_e = select_neurons_scored(g_full, gu_e, dn_e, blob_l["max_abs"][eid], target_width, scorer=scorer)
                    if heal == "none":
                        healed = dn_e[:, k_e].float()
                    elif heal == "diag":
                        healed, _ms, _rm = fit_per_neuron_diag_scale(g_full, dn_e, k_e, ridge_frac=0.05)
                    elif heal == "cvridge":
                        healed, lam_f, _oof = fit_down_proj_cross_seq_cv_ridge(g0_d, g1_d, dn_e, k_e, d_e)
                        if np.isfinite(lam_f):
                            lams.append(lam_f)
                    else:
                        raise ValueError(f"Unknown heal: {heal}")
                    new_gu[eid, :target_width] = gu_e[k_e]
                    new_gu[eid, target_width:] = gu_e[orig_width + k_e]
                    new_dn[eid] = healed.to(dtype=dtype, device=device)

                layer.mlp.experts.gate_up_proj = nn.Parameter(torch.empty(0, device=device))
                layer.mlp.experts.down_proj = nn.Parameter(torch.empty(0, device=device))
                torch.cuda.empty_cache()
                layer.mlp.experts.gate_up_proj = nn.Parameter(new_gu)
                layer.mlp.experts.down_proj = nn.Parameter(new_dn)
                active_neurons += num_experts * target_width
                del blob_l

                if use_alpha:
                    alphas.append(apply_scalar_layer_alpha(layer, moe_in_fast, targets_fast, device, dtype))

            if sequential and li + 1 < num_layers:
                next_s_cpu: List[torch.Tensor] = []
                with torch.no_grad():
                    for aa_cpu, mi_cpu in zip(after_attn_fast, moe_in_fast):
                        next_s_cpu.append((aa_cpu.to(device=device, dtype=dtype) + layer.mlp(mi_cpu.unsqueeze(0).to(device=device, dtype=dtype))[0]).detach().cpu())
                cur_student_cpu = next_s_cpu
            if next_teacher_cpu:
                cur_teacher_cpu = next_teacher_cpu
            del moe_in_fast, after_attn_fast, targets_fast, next_teacher_cpu
            gc.collect()
            torch.cuda.empty_cache()

    build_sec = round(time.time() - t0, 1)
    ppl_bs, mcq_bs = pick_auto_eval_batches(device)
    metrics, _ = evaluate_full_benchmark(
        model, tokenizer, eval_suite, teacher_dom_lp, device, ppl_batch_size=ppl_bs, mcq_batch_size=mcq_bs
    )
    wt2_1024 = compute_wt2_1024(model, tokenizer, device)
    mlp_pct = round(100.0 * (active_neurons * 3 * hidden_dim) / max(1, orig_mlp_params), 3)
    return {
        "name": spec["name"],
        "mlp_pct_of_orig": mlp_pct,
        "median_cv_lam": round(float(np.median(lams)), 4) if lams else None,
        "healed_experts": len(lams),
        "mean_alpha": round(float(np.mean(alphas)), 4) if alphas else 1.0,
        "width_summary": width_summary,
        "build_sec": build_sec,
        "wt2_1024": wt2_1024,
        **metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="allenai/OLMoE-1B-7B-0125-Instruct")
    parser.add_argument("--out-dir", default="/content/maple_wave3")
    parser.add_argument("--teacher-cache-dir", default="/content/maple_resid_ghost/teacher_layers")
    parser.add_argument("--num-seqs", type=int, default=256)
    parser.add_argument("--seq-len", type=int, default=512)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fold_dir = out_dir / "c4_fold_grams"
    report_path = out_dir / "wave3_report.json"

    device = torch.device("cuda:0")
    cap_major, _ = torch.cuda.get_device_capability(device)
    load_dtype = torch.bfloat16 if cap_major >= 8 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=load_dtype, trust_remote_code=True, low_cpu_mem_usage=True, device_map={"": 0}
    )
    model.eval()

    num_layers = len(model.model.layers)
    num_experts = int(model.config.num_experts)
    top_k = int(model.config.num_experts_per_tok)
    orig_width = int(model.config.intermediate_size)
    target_width = orig_width // 2
    hidden_dim = int(model.config.hidden_size)
    orig_mlp_params = num_layers * num_experts * orig_width * 3 * hidden_dim

    eval_suite = load_eval_suite(tokenizer)
    baseline_metrics, teacher_dom_lp = evaluate_full_benchmark(
        model, tokenizer, eval_suite, None, device, ppl_batch_size=2, mcq_batch_size=4
    )
    baseline_metrics["wt2_1024"] = compute_wt2_1024(model, tokenizer, device)
    teacher_layer_paths = save_teacher_layers_to_disk(model, Path(args.teacher_cache_dir))

    log_message(f"Streaming {args.num_seqs}x{args.seq_len} ({args.num_seqs * args.seq_len} tok) clean C4...")
    cal_seqs = build_c4_calibration_sequences(tokenizer, eval_suite["forbidden_13grams"], args.num_seqs, args.seq_len)
    log_message(f"Got {len(cal_seqs)} decontaminated C4 sequences.")

    # Build fold0/fold1 SSD cache once (streaming 1 layer at a time -> ~268 MiB RAM!).
    if not (fold_dir / f"layer_{num_layers - 1:02d}.pt").exists():
        fold_dir.mkdir(parents=True, exist_ok=True)
        cos, sin, causal = _build_position_and_mask(model, args.seq_len, device, load_dtype)
        cur_h: List[torch.Tensor] = []
        with torch.no_grad():
            for seq in cal_seqs:
                inp = torch.tensor([seq], dtype=torch.long, device=device)
                cur_h.append(model.model.embed_tokens(inp)[0].detach().cpu())
        t_cache = time.time()
        for li in range(num_layers):
            layer = model.model.layers[li]
            moe_in: List[torch.Tensor] = []
            nxt_h: List[torch.Tensor] = []
            with torch.no_grad():
                for h_cpu in cur_h:
                    _aa, mi, ho = _olmoe_layer_forward_components(
                        layer, h_cpu.unsqueeze(0).to(device=device, dtype=load_dtype), cos, sin, causal
                    )
                    moe_in.append(mi[0].detach().cpu())
                    nxt_h.append(ho[0].detach().cpu())
            blob = accumulate_split_fold_stats(layer, moe_in, num_experts, top_k, device, load_dtype)
            # Save float32 matrices on SSD (512 MiB/layer) -> fast load, 8 GiB total SSD.
            torch.save(
                {
                    "g0": [m.float() for m in blob["g0"]],
                    "g1": [m.float() for m in blob["g1"]],
                    "max_abs": blob["max_abs"],
                    "counts": blob["counts"],
                },
                fold_dir / f"layer_{li:02d}.pt",
            )
            cur_h = nxt_h
            del moe_in, nxt_h, blob
            gc.collect()
        del cur_h
        log_message(f"Built 16-layer C4 fold Gram cache in {time.time() - t_cache:.1f}s")

    specs: List[Dict[str, Any]] = [
        {"name": "wanda_64x512_c4_zero", "kind": "width", "scorer": "wanda", "heal": "none"},
        {"name": "wanda_64x512_c4_diag", "kind": "width", "scorer": "wanda", "heal": "diag"},
        {"name": "wanda_64x512_c4_cvridge", "kind": "width", "scorer": "wanda", "heal": "cvridge"},
        {"name": "wanda_64x512_c4_cvridge_a", "kind": "width", "scorer": "wanda", "heal": "cvridge", "alpha": True},
        {"name": "wanda_wp_64x512_c4_cv", "kind": "width", "scorer": "weight_prior", "heal": "cvridge"},
        {"name": "wanda_out_64x512_c4_cv", "kind": "width", "scorer": "outlier_protect", "heal": "cvridge"},
        {"name": "wanda_flex_global_c4_cv", "kind": "flex_global", "scorer": "wanda", "heal": "cvridge"},
        {"name": "wanda_64x512_c4_seq_cv_a", "kind": "width", "scorer": "wanda", "heal": "cvridge", "sequential": True, "alpha": True},
        {"name": "maple_32x1024_c4_seq_a", "kind": "expert32", "heal": "none", "sequential": True, "alpha": True},
        {"name": "maple_32x1024_c4_seq_d", "kind": "expert32", "heal": "diag", "sequential": True, "alpha": True},
    ]

    report: Dict[str, Any] = {
        "model_id": args.model_id,
        "cal_tokens": len(cal_seqs) * args.seq_len,
        "baseline": baseline_metrics,
        "results": [],
    }
    for spec in specs:
        entry = run_wave3_spec(
            model, tokenizer, eval_suite, teacher_dom_lp, teacher_layer_paths, cal_seqs, fold_dir,
            num_experts, orig_width, target_width, top_k, orig_mlp_params, spec, device, load_dtype
        )
        report["results"].append(entry)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        log_message(
            f"  {entry['name']:26s} | MLP={entry['mlp_pct_of_orig']:5.2f}% | WT2_1024={entry['wt2_1024']:6.2f} "
            f"| WT2_256={entry['wt2_ppl']:6.2f} | domPPL={entry['avg_dom_ppl']:6.2f} | KLD={entry['avg_dom_kld']:.4f} "
            f"| Top1={entry['avg_dom_top1']:5.2f}% | MCQ={entry['avg_mcq']:5.2f}% | lam={entry['median_cv_lam']} "
            f"| a={entry['mean_alpha']:.2f} | build={entry['build_sec']}s | eval={entry['eval_sec']}s"
        )

    log_message(f"WAVE 3 SHOOTOUT COMPLETE -> {report_path}")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
