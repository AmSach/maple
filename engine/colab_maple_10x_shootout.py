"""MAPLE-10x Same-Byte Shootout (`OLMoE-1B-7B`): FP8, g^2-GPTQ, AWQ, FWHT, FlexBit, SpQ.

Benchmarks EVERY regime head-to-head at exact total `bits/original_weight` (counting weights,
1-bit sparsity bitmaps, FP16 group-64 scales, AND asymmetric zero-point bits honestly!):
  - Wave `8bpw`:   `64E FP8 E4M3` (`8.25 bpw`) vs `64E BlockOBS 7:16` (`8.00 bpw`) vs
                   `32E MAPLE-Seq+alpha` (`8.00 bpw`).
  - Wave `4bpw`:   `64E GPTQ-INT4` (`4.31 bpw`) vs `64E AWQ-INT4` (`4.31 bpw`) vs
                   `64E FWHT+GPTQ-INT4` (`4.31 bpw`) vs `16E MAPLE-Seq+alpha` (`4.00 bpw`).
  - Wave `2_3bpw`: `64E GPTQ-INT3` (`3.30 bpw`) vs `64E FWHT+GPTQ-INT3` (`3.30 bpw`) vs
                   `MAPLE-FlexBit 3.25 bpw` vs `64E GPTQ-INT2` (`2.28 bpw`) vs
                   `64E FWHT+GPTQ-INT2` (`2.28 bpw`) vs `MAPLE-FlexBit 2.25 bpw` vs
                   `MAPLE-SpQ 2.25 bpw` vs `MAPLE-FlexBit 1.75 bpw`.
  - Optional `--with-router-fkl`: runs a clearly labeled `16`-step router-ONLY KL-recovery
    pass (`gate.weight` only, zero expert weight gradients) on the winning quantized model.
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

from colab_maple_all_ratios_shootout import (
    evaluate_reasoning_and_dpma_extras,
    load_extended_eval_data,
)
from colab_maple_fn_novice_shootout import _apply_alpha_inplace, compute_wt2_1024
from colab_maple_resid_ghost_v2 import pick_auto_eval_batches
from colab_maple_sparse24_and_flexe import _build_balanced_65k_calibration
from colab_maple_zero_train_suite import (
    _build_position_and_mask,
    _olmoe_layer_forward_components,
    evaluate_full_benchmark,
    load_eval_suite,
    log_message,
    restore_model_from_disk,
    save_teacher_layers_to_disk,
)
from maple_flexbit_spq import (
    FLEXBIT_DENSE_STATES,
    FLEXBIT_SAFE_STATES,
    SPQ_MIXED_STATES,
    FlexBitState,
    apply_flexbit_spq_layer,
    estimate_expert_flexbit_curves,
    solve_flexbit_spq_allocation,
)
from maple_flexnm_plus import apply_maple_flexnm_plus_layer
from maple_flexvq import FLEXVQ_SAFE_STATES, apply_maple_flexvq_layer, solve_flexvq_allocation
from maple_gptq_awq import apply_maple_gptq_awq_layer
from maple_ldlq_vq import apply_maple_ldlq_vq_layer
from maple_seq_compensate import SequentialCompConfig
from maple_spqr_moe import apply_maple_spqr_moe_layer, compute_spqr_effective_bpw
from maple_v2_solver import solve_layer_pruning
from colab_maple_fn_novice_shootout import _slice_keep_experts_inplace
from colab_maple_zero_train_suite import _profile_layer_on_inputs


def _build_10x_specs(wave: str) -> List[Dict[str, Any]]:
    w8 = [
        {"name": "fp8_e4m3_64e_g64", "kind": "gptq", "mode": "fp8", "bits": 8, "gs": 64, "smooth": False, "bpw_label": 8.25},
        {"name": "fp8_e4m3_62e_g64", "kind": "gptq", "mode": "fp8", "bits": 8, "gs": 64, "keep_k": 62, "smooth": False, "bpw_label": 7.9922},
        {"name": "fp8_e4m3_64e_g2048", "kind": "gptq", "mode": "fp8", "bits": 8, "gs": 2048, "smooth": False, "bpw_label": 8.0078},
        {"name": "int8_awq_64e_g64", "kind": "gptq", "mode": "awq", "bits": 8, "gs": 64, "smooth": True, "bpw_label": 8.375},
    ]
    w4 = [
        {"name": "awq_int4_64e_g64", "kind": "gptq", "mode": "awq", "bits": 4, "gs": 64, "fwht": False, "smooth": False, "bpw_label": 4.3125},
        {"name": "gptq_awq_int4_64e_g64", "kind": "gptq", "mode": "gptq_awq", "bits": 4, "gs": 64, "fwht": False, "smooth": False, "bpw_label": 4.3125},
        {"name": "smooth_fwht_gptq_int4", "kind": "gptq", "mode": "gptq_awq", "bits": 4, "gs": 64, "fwht": True, "smooth": True, "bpw_label": 4.3125},
    ]
    w23 = [
        {"name": "gptq_awq_int3_64e_g64", "kind": "gptq", "mode": "gptq_awq", "bits": 3, "gs": 64, "fwht": False, "smooth": False, "bpw_label": 3.2969},
        {"name": "smooth_fwht_gptq_int3", "kind": "gptq", "mode": "gptq_awq", "bits": 3, "gs": 64, "fwht": True, "smooth": True, "bpw_label": 3.2969},
        {"name": "spqr_int3_0_5pct_fwht", "kind": "spqr", "bits": 3, "gs": 64, "outlier_frac": 0.005, "fwht": True, "smooth": True},
        {"name": "flexbit_3_25bpw", "kind": "flexbit", "space": "dense", "budget_bpw": 3.25, "fwht": False, "bpw_label": 3.25},
        {"name": "gptq_awq_int2_64e_g64", "kind": "gptq", "mode": "gptq_awq", "bits": 2, "gs": 64, "fwht": False, "smooth": False, "bpw_label": 2.2813},
        {"name": "smooth_fwht_gptq_int2", "kind": "gptq", "mode": "gptq_awq", "bits": 2, "gs": 64, "fwht": True, "smooth": True, "bpw_label": 2.2813},
        {"name": "spqr_int2_1_0pct_fwht", "kind": "spqr", "bits": 2, "gs": 64, "outlier_frac": 0.01, "fwht": True, "smooth": True},
        # Post-fix (5606804 additive += SpQR residual + 51104ac hub-robust FlexBit >=INT3):
        {"name": "spqr_fix_int3_0_5pct_fwht", "kind": "spqr", "bits": 3, "gs": 64, "outlier_frac": 0.005, "fwht": True, "smooth": True},
        {"name": "spqr_fix_int2_1_0pct_fwht", "kind": "spqr", "bits": 2, "gs": 64, "outlier_frac": 0.01, "fwht": True, "smooth": True},
        {"name": "flexbit_hubrob_3_25bpw", "kind": "flexbit", "space": "dense", "budget_bpw": 3.25, "fwht": True, "hub_robust": True, "min_kept": 64, "bpw_label": 3.25},
        {"name": "flexbit_safe_3_55bpw", "kind": "flexbit", "space": "safe", "budget_bpw": 3.55, "fwht": True, "hub_robust": True, "min_kept": 64, "bpw_label": 3.55},
        {"name": "flexbit_hubrob_2_25bpw", "kind": "flexbit", "space": "dense", "budget_bpw": 2.25, "fwht": True, "hub_robust": True, "min_kept": 64, "bpw_label": 2.25},
    ]
    w_vq = [
        # Priority 1: Controlled A/B fixing apply_row_rescale=False + SmoothSwiGLU on flagship FlexBit safe.
        {"name": "flexbit_safe_smooth_3_55bpw", "kind": "flexbit", "space": "safe", "budget_bpw": 3.55, "fwht": True, "smooth": True, "row_rescale": False, "hub_robust": True, "min_kept": 64, "bpw_label": 3.55},
        {"name": "flexbit_safe_smooth_3_80bpw", "kind": "flexbit", "space": "safe", "budget_bpw": 3.80, "fwht": True, "smooth": True, "row_rescale": False, "hub_robust": True, "min_kept": 64, "bpw_label": 3.80},
        # Priority 2: RHT + antipodal Gaussian block-LDLQ vector quant (exact Schur fix 744357b).
        {"name": "ldlq_vq4d_256_rht", "kind": "ldlq_vq", "scheme": "vq4d_256", "gs": 64, "rht": True, "smooth": True, "bpw_label": 2.25},
        {"name": "ldlq_vq2d_64_rht", "kind": "ldlq_vq", "scheme": "vq2d_64", "gs": 64, "rht": True, "smooth": True, "bpw_label": 3.25},
        {"name": "ldlq_vq4d_64_rht", "kind": "ldlq_vq", "scheme": "vq4d_64", "gs": 64, "rht": True, "smooth": True, "bpw_label": 1.75},
        {"name": "ldlq_nf2_rht", "kind": "ldlq_vq", "scheme": "nf2", "gs": 64, "rht": True, "smooth": True, "bpw_label": 2.25},
    ]
    w_flexvq = [
        {"name": "flexvq_2_75bpw", "kind": "flexvq", "space": "flexvq_safe", "budget_bpw": 2.75, "hub_robust": True, "bpw_label": 2.75},
        {"name": "flexvq_3_00bpw", "kind": "flexvq", "space": "flexvq_safe", "budget_bpw": 3.00, "hub_robust": True, "bpw_label": 3.00},
        {"name": "flexvq_3_55bpw", "kind": "flexvq", "space": "flexvq_safe", "budget_bpw": 3.55, "hub_robust": True, "bpw_label": 3.55},
    ]
    if wave == "8bpw":
        return w8
    if wave == "4bpw":
        return w4
    if wave == "2_3bpw":
        return w23
    if wave == "vq":
        return w_vq
    if wave == "flexvq":
        return w_flexvq
    return w8 + w4 + w23 + w_vq + w_flexvq


def _compute_or_load_teacher_dom_lp(
    model: nn.Module,
    eval_suite: Dict[str, Any],
    cache_path: Path,
    device: torch.device,
) -> Dict[str, List[torch.Tensor]]:
    if cache_path.exists():
        log_message(f"Loaded cached teacher_dom_lp from {cache_path}")
        return torch.load(cache_path, map_location="cpu", weights_only=False)
    log_message("Computing teacher_dom_lp on unpruned model for exact KLD/Top-1...")
    out: Dict[str, List[torch.Tensor]] = {}
    ppl_bs, _ = pick_auto_eval_batches(device)
    with torch.no_grad():
        for dname, dwins in eval_suite["domain_windows"].items():
            saved: List[torch.Tensor] = []
            for start_i in range(0, len(dwins), ppl_bs):
                inp = torch.tensor(dwins[start_i : start_i + ppl_bs], dtype=torch.long, device=device)
                logits = model(input_ids=inp).logits[:, :-1, :].float()
                log_q = F.log_softmax(logits, dim=-1)
                for b_off in range(log_q.shape[0]):
                    saved.append(log_q[b_off].to(torch.float16).cpu())
            out[dname] = saved
    torch.save(out, cache_path)
    return out


def _router_only_fkl_recovery(
    model: nn.Module,
    cal_seqs: Sequence[Sequence[int]],
    teacher_logits_cpu: List[torch.Tensor],
    device: torch.device,
    steps: int = 16,
    lr: float = 2e-4,
) -> float:
    """Optional hybrid recovery: tune ONLY `mlp.gate.weight` using FP32 master weights (zero expert grads)."""
    gate_params = [layer.mlp.gate.weight for layer in model.model.layers]
    orig_dtypes = [gp.dtype for gp in gate_params]
    saved_weights = [gp.detach().clone() for gp in gate_params]
    for p in model.parameters():
        p.requires_grad_(False)
    # Keep FP32 master parameters so AdamW eps/sqrt(v) never underflows to NaN in FP16.
    master_params = [gp.detach().float().clone().requires_grad_(True) for gp in gate_params]
    for gp in gate_params:
        gp.requires_grad_(True)
    opt = torch.optim.AdamW(master_params, lr=lr, weight_decay=0.0, eps=1e-8)
    t0 = time.time()
    n_seq = min(len(cal_seqs), len(teacher_logits_cpu))
    model.train()
    diverged = False
    for step in range(steps):
        idx = step % n_seq
        inp = torch.tensor([cal_seqs[idx]], dtype=torch.long, device=device)
        t_lp = teacher_logits_cpu[idx].to(device=device, dtype=torch.float32)
        logits = model(input_ids=inp).logits[0].float()
        s_lp = F.log_softmax(logits, dim=-1)
        loss = (torch.exp(t_lp) * (t_lp - s_lp)).sum(dim=-1).mean()
        if not torch.isfinite(loss):
            log_message(f"  [routerfkl] non-finite loss at step {step}; rolling back gate weights")
            diverged = True
            break
        opt.zero_grad(set_to_none=True)
        for mp in master_params:
            mp.grad = None
        loss.backward()
        grad_ok = True
        for gp, mp in zip(gate_params, master_params):
            if gp.grad is None or not torch.isfinite(gp.grad).all():
                grad_ok = False
                break
            mp.grad = gp.grad.detach().float()
            gp.grad = None
        if not grad_ok:
            log_message(f"  [routerfkl] non-finite grad at step {step}; rolling back gate weights")
            diverged = True
            break
        torch.nn.utils.clip_grad_norm_(master_params, 1.0)
        opt.step()
        with torch.no_grad():
            for gp, mp, odt in zip(gate_params, master_params, orig_dtypes):
                gp.data.copy_(mp.to(odt))
    if diverged:
        with torch.no_grad():
            for gp, sw in zip(gate_params, saved_weights):
                gp.data.copy_(sw)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return round(time.time() - t0, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="MAPLE-10x same-byte shootout")
    parser.add_argument("--model-id", default="allenai/OLMoE-1B-7B-0125-Instruct")
    parser.add_argument("--out-dir", default="/content/maple_10x")
    parser.add_argument("--teacher-cache-dir", default="/content/maple_all_ratios/teacher_layers")
    parser.add_argument(
        "--reuse-baseline-json",
        default="/content/maple_all_ratios/all_ratios_reasoning_gate.json",
    )
    parser.add_argument("--wave", choices=["8bpw", "4bpw", "2_3bpw", "vq", "flexvq", "all"], default="all")
    parser.add_argument("--with-reasoning", action="store_true")
    parser.add_argument("--with-router-fkl", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"maple_10x_{args.wave}.json"

    existing: Dict[str, Any] = {}
    done_names: set[str] = set()
    if args.resume and report_path.exists():
        existing = json.loads(report_path.read_text(encoding="utf-8"))
        done_names = {row["name"] for row in existing.get("results", [])}
        log_message(f"Resuming {report_path}: {len(done_names)} runs already done")

    device = torch.device("cuda:0")
    cap_major, _ = torch.cuda.get_device_capability(device)
    load_dtype = torch.bfloat16 if cap_major >= 8 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    # Convert transformers 5.24.1 MoE weights on CPU first to prevent 15 GiB T4 concat OOM.
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=load_dtype, trust_remote_code=True, low_cpu_mem_usage=True
    ).to(device)
    model.eval()
    num_layers = len(model.model.layers)
    num_experts = int(model.config.num_experts)
    top_k = int(model.config.num_experts_per_tok)

    eval_suite = load_eval_suite(tokenizer)
    ext_data = load_extended_eval_data() if args.with_reasoning else {}
    teacher_lp_path = out_dir / "teacher_dom_lp.pt"

    if existing.get("baseline"):
        baseline_metrics = existing["baseline"]
        teacher_dom_lp = _compute_or_load_teacher_dom_lp(model, eval_suite, teacher_lp_path, device)
    elif args.reuse_baseline_json and Path(args.reuse_baseline_json).exists():
        reused = json.loads(Path(args.reuse_baseline_json).read_text(encoding="utf-8"))
        if reused.get("baseline"):
            baseline_metrics = reused["baseline"]
            log_message(f"Reused verified baseline from {args.reuse_baseline_json} (skipped 10-min eval)")
            teacher_dom_lp = _compute_or_load_teacher_dom_lp(model, eval_suite, teacher_lp_path, device)
            report_path.write_text(
                json.dumps({"model_id": args.model_id, "wave": args.wave, "baseline": baseline_metrics, "results": []}, indent=2),
                encoding="utf-8",
            )
        else:
            baseline_metrics, teacher_dom_lp = evaluate_full_benchmark(
                model, tokenizer, eval_suite, None, device, ppl_batch_size=2, mcq_batch_size=4
            )
            if teacher_dom_lp is not None:
                torch.save(teacher_dom_lp, teacher_lp_path)
            baseline_metrics["wt2_1024"] = compute_wt2_1024(model, tokenizer, device)
            if args.with_reasoning:
                baseline_metrics["extended"] = evaluate_reasoning_and_dpma_extras(model, tokenizer, ext_data, device)
            report_path.write_text(
                json.dumps({"model_id": args.model_id, "wave": args.wave, "baseline": baseline_metrics, "results": []}, indent=2),
                encoding="utf-8",
            )
    else:
        baseline_metrics, teacher_dom_lp = evaluate_full_benchmark(
            model, tokenizer, eval_suite, None, device, ppl_batch_size=2, mcq_batch_size=4
        )
        if teacher_dom_lp is not None:
            torch.save(teacher_dom_lp, teacher_lp_path)
        baseline_metrics["wt2_1024"] = compute_wt2_1024(model, tokenizer, device)
        if args.with_reasoning:
            baseline_metrics["extended"] = evaluate_reasoning_and_dpma_extras(model, tokenizer, ext_data, device)
        report_path.write_text(
            json.dumps({"model_id": args.model_id, "wave": args.wave, "baseline": baseline_metrics, "results": []}, indent=2),
            encoding="utf-8",
        )

    teacher_layer_paths = save_teacher_layers_to_disk(model, Path(args.teacher_cache_dir))
    cal_seqs = _build_balanced_65k_calibration(tokenizer, eval_suite["forbidden_13grams"])
    cos, sin, causal = _build_position_and_mask(model, len(cal_seqs[0]), device, load_dtype)
    comp_cfg = SequentialCompConfig(alpha_ridge_frac=0.005, alpha_min=0.45, alpha_max=1.85)
    active_specs = _build_10x_specs(args.wave)

    # Precompute exact per-expert rate-distortion curves once per candidate state space.
    curve_cache: Dict[str, np.ndarray] = {}
    state_spaces: Dict[str, Sequence[FlexBitState]] = {
        "dense": FLEXBIT_DENSE_STATES,
        "safe": FLEXBIT_SAFE_STATES,
        "mixed": SPQ_MIXED_STATES,
    }
    needed_spaces = {str(s["space"]) for s in active_specs if s["kind"] in ("flexbit", "flexvq")}
    for sp_name in sorted(needed_spaces):
        if sp_name == "flexvq_safe":
            dense_file = out_dir / "curves_dense.npz"
            if dense_file.exists():
                arr = np.load(dense_file)["curves"][:, 1:4]
                curve_cache["flexvq_safe"] = arr
                log_message(f"Derived curves[flexvq_safe] shape={arr.shape} from cached {dense_file}")
                continue
        if sp_name == "safe":
            dense_file = out_dir / "curves_dense.npz"
            if dense_file.exists():
                arr = np.load(dense_file)["curves"][:, 2:]
                curve_cache["safe"] = arr
                log_message(f"Derived curves[safe] shape={arr.shape} from cached {dense_file}")
                continue
        curve_file = out_dir / f"curves_{sp_name}.npz"
        if curve_file.exists():
            arr = np.load(curve_file)["curves"]
            curve_cache[sp_name] = arr
            log_message(f"Loaded cached curves[{sp_name}] shape={arr.shape} from {curve_file}")
            continue
        states = state_spaces[sp_name]
        log_message(f"Precomputing exact activation-MSE rate-distortion curves for space={sp_name} ({len(states)} states)...")
        cur_p = [model.model.embed_tokens(torch.tensor([s], dtype=torch.long, device=device))[0].detach().cpu() for s in cal_seqs]
        per_layer_curves: List[np.ndarray] = []
        for li in range(num_layers):
            layer = model.model.layers[li]
            mi_p, nxt_p = [], []
            with torch.no_grad():
                for th_cpu in cur_p:
                    _, mi_t, ho_t = _olmoe_layer_forward_components(
                        layer, th_cpu.unsqueeze(0).to(device=device, dtype=load_dtype), cos, sin, causal
                    )
                    mi_p.append(mi_t[0].detach().cpu())
                    nxt_p.append(ho_t[0].detach().cpu())
            c_l = estimate_expert_flexbit_curves(
                layer, mi_p, num_experts=num_experts, top_k=top_k, device=device, states=states
            )
            layer_e = max(float(c_l[:, 0].sum()), 1e-8)
            per_layer_curves.append(c_l / layer_e)
            cur_p = nxt_p
            del mi_p, nxt_p
            gc.collect()
            torch.cuda.empty_cache()
        stacked = np.concatenate(per_layer_curves, axis=0)
        np.savez_compressed(curve_file, curves=stacked)
        curve_cache[sp_name] = stacked
        log_message(f"  Saved curves[{sp_name}] shape={stacked.shape} -> {curve_file}")

    teacher_logits_cpu: List[torch.Tensor] = []
    if args.with_router_fkl:
        with torch.no_grad():
            for seq in cal_seqs[:16]:
                inp = torch.tensor([seq], dtype=torch.long, device=device)
                lp = F.log_softmax(model(input_ids=inp).logits[0].float(), dim=-1)
                teacher_logits_cpu.append(lp.to(torch.float16).cpu())

    report: Dict[str, Any] = {
        "model_id": args.model_id,
        "wave": args.wave,
        "baseline": baseline_metrics,
        "results": list(existing.get("results", [])),
    }

    for spec in active_specs:
        if spec["name"] in done_names:
            continue
        t0 = time.time()
        restore_model_from_disk(model, teacher_layer_paths, num_experts, device, load_dtype)
        cur_t = [model.model.embed_tokens(torch.tensor([s], dtype=torch.long, device=device))[0].detach().cpu() for s in cal_seqs]
        cur_s = [h.clone() for h in cur_t]

        alloc_summary: Dict[str, float] = {}
        state_plan: Optional[List[int]] = None
        states_used: Optional[Sequence[FlexBitState]] = None
        if spec["kind"] == "flexvq":
            state_plan, alloc_summary = solve_flexvq_allocation(
                curve_cache[str(spec["space"])],
                budget_bpw_total=float(spec["budget_bpw"]),
                num_layers=num_layers,
                experts_per_layer=num_experts,
                states=FLEXVQ_SAFE_STATES,
                hub_robust=bool(spec.get("hub_robust", True)),
            )
        elif spec["kind"] == "flexbit":
            sp_name = str(spec["space"])
            states_used = state_spaces[sp_name]
            state_plan, alloc_summary = solve_flexbit_spq_allocation(
                curve_cache[sp_name],
                states=states_used,
                budget_bpw_total=float(spec["budget_bpw"]),
                num_layers=num_layers,
                experts_per_layer=num_experts,
                min_kept_per_layer=int(spec.get("min_kept", top_k)),
                hub_robust=bool(spec.get("hub_robust", False)),
            )

        realized_layer_bpws: List[float] = []
        for li in range(num_layers):
            layer = model.model.layers[li]
            mi_l, aa_l, tg_l, nxt_t = [], [], [], []
            with torch.no_grad():
                for s_idx, th_cpu in enumerate(cur_t):
                    aa_t, mi_t, ho_t = _olmoe_layer_forward_components(
                        layer, th_cpu.unsqueeze(0).to(device=device, dtype=load_dtype), cos, sin, causal
                    )
                    nxt_t.append(ho_t[0].detach().cpu())
                    aa_s, mi_s, _ = _olmoe_layer_forward_components(
                        layer, cur_s[s_idx].unsqueeze(0).to(device=device, dtype=load_dtype), cos, sin, causal
                    )
                    aa_l.append(aa_s[0].detach().cpu())
                    mi_l.append(mi_s[0].detach().cpu())
                    tg_l.append((ho_t[0] - aa_s[0]).to(torch.float16).cpu())

            if spec["kind"] == "gptq":
                eff_experts = num_experts
                keep_k = int(spec.get("keep_k", num_experts))
                if keep_k < num_experts:
                    stats, _ = _profile_layer_on_inputs(layer, mi_l, num_experts, top_k, False, device, load_dtype)
                    keep_idx = solve_layer_pruning(stats, target_experts=keep_k, method="maple_v2_gram").keep_indices
                    _slice_keep_experts_inplace(layer, keep_idx, device)
                    idx_t = torch.tensor(keep_idx, dtype=torch.long, device=device)
                    layer.mlp.gate.weight = nn.Parameter(layer.mlp.gate.weight.data[idx_t].contiguous())
                    layer.mlp.gate.num_experts = len(keep_idx)
                    eff_experts = len(keep_idx)
                apply_maple_gptq_awq_layer(
                    layer,
                    mi_l,
                    num_experts=eff_experts,
                    top_k=top_k,
                    device=device,
                    dtype=load_dtype,
                    bits=int(spec["bits"]),
                    group_size=int(spec["gs"]),
                    mode=str(spec["mode"]),
                    use_fwht=bool(spec.get("fwht", False)),
                    use_smooth_swiglu=bool(spec.get("smooth", False)),
                )
                _apply_alpha_inplace(layer, mi_l, tg_l, top_k, comp_cfg, device, load_dtype)
                realized_layer_bpws.append(float(spec["bpw_label"]))
            elif spec["kind"] == "ldlq_vq":
                vq_diag = apply_maple_ldlq_vq_layer(
                    layer,
                    mi_l,
                    num_experts=num_experts,
                    top_k=top_k,
                    device=device,
                    dtype=load_dtype,
                    scheme_name=str(spec["scheme"]),
                    group_size=int(spec["gs"]),
                    use_rht=bool(spec.get("rht", True)),
                    use_smooth_swiglu=bool(spec.get("smooth", True)),
                )
                _apply_alpha_inplace(layer, mi_l, tg_l, top_k, comp_cfg, device, load_dtype)
                realized_layer_bpws.append(float(vq_diag["effective_bpw"]))
            elif spec["kind"] == "spqr":
                sp_diag = apply_maple_spqr_moe_layer(
                    layer,
                    mi_l,
                    num_experts=num_experts,
                    top_k=top_k,
                    device=device,
                    dtype=load_dtype,
                    bits=int(spec["bits"]),
                    group_size=int(spec["gs"]),
                    outlier_frac=float(spec["outlier_frac"]),
                    use_fwht=bool(spec.get("fwht", True)),
                    use_smooth_swiglu=bool(spec.get("smooth", True)),
                    apply_row_rescale=False,
                )
                _apply_alpha_inplace(layer, mi_l, tg_l, top_k, comp_cfg, device, load_dtype)
                realized_layer_bpws.append(float(sp_diag["effective_bpw"]))
            elif spec["kind"] == "blockobs":
                apply_maple_flexnm_plus_layer(
                    layer,
                    mi_l,
                    num_experts=num_experts,
                    top_k=top_k,
                    device=device,
                    dtype=load_dtype,
                    keep_n=int(spec["keep_n"]),
                    router_weight_power=2.0,
                    ridge_frac=0.02,
                    apply_row_rescale=True,
                    recompute_down_hessian=True,
                )
                _apply_alpha_inplace(layer, mi_l, tg_l, top_k, comp_cfg, device, load_dtype)
                realized_layer_bpws.append(float(spec["bpw_label"]))
            elif spec["kind"] == "flexvq" and state_plan is not None:
                l_states = state_plan[li * num_experts : (li + 1) * num_experts]
                fv_info = apply_maple_flexvq_layer(
                    layer,
                    mi_l,
                    state_indices=l_states,
                    top_k=top_k,
                    device=device,
                    dtype=load_dtype,
                    states=FLEXVQ_SAFE_STATES,
                    use_smooth_swiglu=True,
                )
                _apply_alpha_inplace(layer, mi_l, tg_l, top_k, comp_cfg, device, load_dtype)
                realized_layer_bpws.append(float(fv_info["layer_bpw"]))
            elif spec["kind"] == "flexbit" and state_plan is not None and states_used is not None:
                l_states = state_plan[li * num_experts : (li + 1) * num_experts]
                st_info = apply_flexbit_spq_layer(
                    layer,
                    mi_l,
                    state_indices=l_states,
                    states=states_used,
                    top_k=top_k,
                    device=device,
                    dtype=load_dtype,
                    use_fwht=bool(spec.get("fwht", False)),
                    use_smooth_swiglu=bool(spec.get("smooth", False)),
                    apply_row_rescale=bool(spec.get("row_rescale", True)),
                )
                _apply_alpha_inplace(layer, mi_l, tg_l, top_k, comp_cfg, device, load_dtype)
                realized_layer_bpws.append(float(st_info["layer_bpw"]))

            if li in (0, 7, 15):
                log_message(f"    [{spec['name']}] L{li:02d}/{num_layers - 1:02d} done ({time.time() - t0:.1f}s elapsed)")

            if li + 1 < num_layers:
                nxt_s = []
                with torch.no_grad():
                    for aa_cpu, mi_cpu in zip(aa_l, mi_l):
                        out_s = aa_cpu.to(device=device, dtype=load_dtype) + layer.mlp(mi_cpu.unsqueeze(0).to(device=device, dtype=load_dtype))[0]
                        nxt_s.append(out_s.detach().cpu())
                cur_s = nxt_s
            cur_t = nxt_t
            del mi_l, aa_l, tg_l, nxt_t
            gc.collect()
            torch.cuda.empty_cache()

        build_sec = round(time.time() - t0, 1)
        ppl_bs, mcq_bs = pick_auto_eval_batches(device)
        metrics, _ = evaluate_full_benchmark(
            model, tokenizer, eval_suite, teacher_dom_lp, device, ppl_batch_size=ppl_bs, mcq_batch_size=mcq_bs
        )
        metrics["wt2_1024"] = compute_wt2_1024(model, tokenizer, device)
        if args.with_reasoning:
            metrics["extended"] = evaluate_reasoning_and_dpma_extras(model, tokenizer, ext_data, device)

        mean_bpw = round(sum(realized_layer_bpws) / float(max(1, len(realized_layer_bpws))), 4)
        row = {
            "name": spec["name"],
            "kind": spec["kind"],
            "bpw_total": mean_bpw,
            "mlp_pct_fp16": round(100.0 * mean_bpw / 16.0, 2),
            "build_sec": build_sec,
            "alloc_summary": alloc_summary,
            "gradient_steps": 0,
            **metrics,
        }
        report["results"].append(row)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        log_message(
            f"  {spec['name']:<26s} | bpw={mean_bpw:5.3f} ({row['mlp_pct_fp16']:5.1f}% FP16) | "
            f"WT2_1024={row['wt2_1024']:6.2f} | KLD={row['avg_dom_kld']:5.3f} | "
            f"MCQ={row['avg_mcq']:5.2f}% | ext={row.get('extended')} | build={build_sec:.1f}s"
        )

    # Run 16-step router-ONLY FKL recovery ONLY ONCE on the single winning <=3.9 bpw zero-grad model
    # (saves ~90 min across candidates while including FlexBit safe 3.55/3.80 bpw + all LDLQ-VQ models).
    if args.with_router_fkl and teacher_logits_cpu:
        eligible = [
            r for r in report["results"] if int(r.get("gradient_steps", 0)) == 0 and float(r["bpw_total"]) <= 3.9
        ]
        if eligible:
            best_row = min(eligible, key=lambda r: float(r["wt2_1024"]))
            fkl_name = f"{best_row['name']}_routerfkl16"
            if fkl_name not in {r["name"] for r in report["results"]}:
                best_spec = next((s for s in active_specs if s["name"] == best_row["name"]), None)
                if best_spec is not None:
                    log_message(f"Running routerfkl16 ONLY on winning zero-grad model: {best_spec['name']} (WT2_1024={best_row['wt2_1024']})")
                    t_r = time.time()
                    restore_model_from_disk(model, teacher_layer_paths, num_experts, device, load_dtype)
                    cur_t = [model.model.embed_tokens(torch.tensor([s], dtype=torch.long, device=device))[0].detach().cpu() for s in cal_seqs]
                    cur_s = [h.clone() for h in cur_t]
                    alloc_s: Dict[str, float] = {}
                    s_plan: Optional[List[int]] = None
                    s_used: Optional[Sequence[FlexBitState]] = None
                    if best_spec["kind"] == "flexbit":
                        sp_name = str(best_spec["space"])
                        s_used = state_spaces[sp_name]
                        s_plan, alloc_s = solve_flexbit_spq_allocation(
                            curve_cache[sp_name], states=s_used, budget_bpw_total=float(best_spec["budget_bpw"]),
                            num_layers=num_layers, experts_per_layer=num_experts,
                            min_kept_per_layer=int(best_spec.get("min_kept", top_k)),
                            hub_robust=bool(best_spec.get("hub_robust", False)),
                        )
                    for li in range(num_layers):
                        layer = model.model.layers[li]
                        mi_l, aa_l, tg_l, nxt_t = [], [], [], []
                        with torch.no_grad():
                            for s_idx, th_cpu in enumerate(cur_t):
                                aa_t, mi_t, ho_t = _olmoe_layer_forward_components(
                                    layer, th_cpu.unsqueeze(0).to(device=device, dtype=load_dtype), cos, sin, causal
                                )
                                nxt_t.append(ho_t[0].detach().cpu())
                                aa_s, mi_s, _ = _olmoe_layer_forward_components(
                                    layer, cur_s[s_idx].unsqueeze(0).to(device=device, dtype=load_dtype), cos, sin, causal
                                )
                                aa_l.append(aa_s[0].detach().cpu())
                                mi_l.append(mi_s[0].detach().cpu())
                                tg_l.append((ho_t[0] - aa_s[0]).to(torch.float16).cpu())
                        if best_spec["kind"] == "gptq":
                            apply_maple_gptq_awq_layer(
                                layer, mi_l, num_experts=num_experts, top_k=top_k, device=device, dtype=load_dtype,
                                bits=int(best_spec["bits"]), group_size=int(best_spec["gs"]), mode=str(best_spec["mode"]),
                                use_fwht=bool(best_spec.get("fwht", False)), use_smooth_swiglu=bool(best_spec.get("smooth", False)),
                            )
                        elif best_spec["kind"] == "ldlq_vq":
                            apply_maple_ldlq_vq_layer(
                                layer, mi_l, num_experts=num_experts, top_k=top_k, device=device, dtype=load_dtype,
                                scheme_name=str(best_spec["scheme"]), group_size=int(best_spec["gs"]),
                                use_rht=bool(best_spec.get("rht", True)),
                                use_smooth_swiglu=bool(best_spec.get("smooth", True)),
                            )
                        elif best_spec["kind"] == "spqr":
                            apply_maple_spqr_moe_layer(
                                layer, mi_l, num_experts=num_experts, top_k=top_k, device=device, dtype=load_dtype,
                                bits=int(best_spec["bits"]), group_size=int(best_spec["gs"]),
                                outlier_frac=float(best_spec["outlier_frac"]), use_fwht=bool(best_spec.get("fwht", True)),
                                use_smooth_swiglu=bool(best_spec.get("smooth", True)), apply_row_rescale=False,
                            )
                        elif best_spec["kind"] == "flexbit" and s_plan is not None and s_used is not None:
                            apply_flexbit_spq_layer(
                                layer, mi_l, state_indices=s_plan[li * num_experts : (li + 1) * num_experts],
                                states=s_used, top_k=top_k, device=device, dtype=load_dtype,
                                use_fwht=bool(best_spec.get("fwht", False)),
                                use_smooth_swiglu=bool(best_spec.get("smooth", False)),
                                apply_row_rescale=bool(best_spec.get("row_rescale", True)),
                            )
                        _apply_alpha_inplace(layer, mi_l, tg_l, top_k, comp_cfg, device, load_dtype)
                        if li + 1 < num_layers:
                            nxt_s = []
                            with torch.no_grad():
                                for aa_cpu, mi_cpu in zip(aa_l, mi_l):
                                    out_s = aa_cpu.to(device=device, dtype=load_dtype) + layer.mlp(mi_cpu.unsqueeze(0).to(device=device, dtype=load_dtype))[0]
                                    nxt_s.append(out_s.detach().cpu())
                            cur_s = nxt_s
                        cur_t = nxt_t
                        del mi_l, aa_l, tg_l, nxt_t
                        gc.collect()
                        torch.cuda.empty_cache()
                    rec_sec = _router_only_fkl_recovery(model, cal_seqs, teacher_logits_cpu, device, steps=16)
                    ppl_bs, mcq_bs = pick_auto_eval_batches(device)
                    rec_m, _ = evaluate_full_benchmark(
                        model, tokenizer, eval_suite, teacher_dom_lp, device, ppl_batch_size=ppl_bs, mcq_batch_size=mcq_bs
                    )
                    rec_m["wt2_1024"] = compute_wt2_1024(model, tokenizer, device)
                    if args.with_reasoning:
                        rec_m["extended"] = evaluate_reasoning_and_dpma_extras(model, tokenizer, ext_data, device)
                    rec_row = {
                        "name": fkl_name,
                        "kind": f"{best_spec['kind']}_routerfkl",
                        "bpw_total": best_row["bpw_total"],
                        "mlp_pct_fp16": best_row["mlp_pct_fp16"],
                        "build_sec": round(time.time() - t_r, 1),
                        "alloc_summary": alloc_s or best_row.get("alloc_summary", {}),
                        "gradient_steps": 16,
                        **rec_m,
                    }
                    report["results"].append(rec_row)
                    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                    log_message(
                        f"  {rec_row['name']:<26s} | bpw={rec_row['bpw_total']:5.3f} | "
                        f"WT2_1024={rec_row['wt2_1024']:6.2f} | KLD={rec_row['avg_dom_kld']:5.3f} | "
                        f"MCQ={rec_row['avg_mcq']:5.2f}% | ext={rec_row.get('extended')}"
                    )


if __name__ == "__main__":
    main()
