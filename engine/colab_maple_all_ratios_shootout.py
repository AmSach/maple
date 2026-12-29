"""All-Ratio, All-Engine, All-Precision & Reasoning-Verified MAPLE Shootout (`OLMoE-1B-7B`).

Systematically tests EVERY compression regime (75%, 50%, 37.5%, 25% FP16 AND 1.9-4.25 bpw
quantized co-design) across ALL deployment tracks:
  - Track A (`dense`): unmodified stock kernels (`llama.cpp`/`vLLM`/`MLX`):
      `REAP+alpha`, `MAPLE-Seq+alpha`, `MAPLE-Absorb` (NEW closed-form router forwarding),
      and faithful `DPMA` (`arXiv:2611.27759`, shortened schedule explicitly logged!)
  - Track B (`elastic_fp16`): `FlexNM` uniform (`11:16`, `7:16`, `5:16`, `3:16`), Hybrid
      (`48E 7:16`, `32E 7:16`), and `MAPLE-Elastic` knapsack `(0 | n_e:16 | 16)` across
      `12.0`, `8.0`, `6.0`, and `4.0` exact total FP16+bitmap bits/weight!
  - Track C (`quant_bpw`): Head-to-head real `bits/original_weight` (weights + bitmap + g64 scales!):
      `64E INT4` (`4.25 bpw`), `64E INT2` (`2.25 bpw`), `32E MAPLE-Seq INT4` (`2.125 bpw`),
      `64E 4:16 INT4` (`2.0625 bpw`), `48E 6:16 INT4` (`1.945 bpw`), `64E 7:16 INT2` (`1.984 bpw`),
      and `MAPLE-Elastic + INT4` (`2.12 bpw`)!
  - Evaluates BOTH 6-MCQ + WT2_1024/256 + Code/Math/Prose PPL/KLD/Top1 AND extended
    `PIQA`, `MMLU`, `GSM8K` CoT, `HumanEval` Pass@1, and `loop_pct`!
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
from colab_maple_resid_ghost_v2 import pick_auto_eval_batches
from colab_maple_sparse24_and_flexe import _build_balanced_65k_calibration
from colab_maple_zero_train_suite import (
    _build_position_and_mask,
    _olmoe_layer_forward_components,
    _profile_layer_on_inputs,
    evaluate_full_benchmark,
    load_eval_suite,
    log_message,
    restore_model_from_disk,
    save_teacher_layers_to_disk,
)
from maple_dpma_baseline import DPMAConfig, DPMAMoeWrapper, apply_dpma_forward_to_layer
from maple_flexnm_kernel import benchmark_flexnm_cuda
from maple_flexnm_plus import apply_maple_flexnm_plus_layer
from maple_elastic import (
    DEFAULT_ELASTIC_LEVELS,
    apply_mixed_nm_and_quant_to_layer,
    compute_exact_mlp_bpw,
    estimate_expert_nm_error_curves,
    fit_closed_form_router_absorb,
    quantize_group_symmetric,
    solve_elastic_expert_allocation,
)
from maple_major_baselines import (
    build_hcsmoe_clusters,
    build_msmoe_clusters,
    compute_expert_repr_and_freq,
    merge_experts_inplace_from_clusters,
    solve_diep_pruning_layer,
)
from maple_baselines_hope import build_hope_unsigned_f_matrix, solve_hope_slsqp_qp
from maple_fn_novice import solve_fn_independent_keep
from maple_reasoning_eval import evaluate_reasoning_and_dpma_extras, load_extended_eval_data
from maple_seq_compensate import SequentialCompConfig
from maple_v2_solver import solve_layer_pruning


def _slice_experts_and_gate_inplace(
    layer: nn.Module,
    keep_indices: List[int],
    device: torch.device,
    slice_gate: bool = True,
) -> None:
    """Slice `experts` (via 3-arg `_slice_keep_experts_inplace`) and optionally `gate.weight`."""
    _slice_keep_experts_inplace(layer, keep_indices, device)
    if slice_gate:
        idx_t = torch.tensor(keep_indices, dtype=torch.long, device=device)
        new_gate = layer.mlp.gate.weight.data[idx_t].contiguous()
        layer.mlp.gate.weight = nn.Parameter(new_gate)
        layer.mlp.gate.num_experts = len(keep_indices)


def _apply_closed_form_absorb_wrapper(
    layer: nn.Module,
    keep_indices: Sequence[int],
    gram_signed: np.ndarray,
    num_experts: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Slice kept experts physically and wrap layer with closed-form `MAPLE-Absorb` forwarding."""
    targets, gains = fit_closed_form_router_absorb(gram_signed, keep_indices, num_experts=num_experts)
    fwd_mat = torch.zeros((num_experts, num_experts), dtype=torch.float32)
    for eid in range(num_experts):
        fwd_mat[eid, int(targets[eid])] = float(gains[eid])
    _slice_experts_and_gate_inplace(layer, list(keep_indices), device, slice_gate=False)
    layer.mlp = DPMAMoeWrapper(layer.mlp, keep_indices, fwd_mat, top_k=top_k).to(device)


def _quantize_all_experts_inplace(layer: nn.Module, bits: int, group_size: int = 64) -> None:
    """Apply symmetric group quantization to all experts inside one layer (exact dense baseline)."""
    if bits >= 16:
        return
    experts = layer.mlp.experts
    num_experts = int(experts.down_proj.shape[0])
    for eid in range(num_experts):
        experts.gate_up_proj.data[eid] = quantize_group_symmetric(
            experts.gate_up_proj.data[eid], bits=bits, group_size=group_size, preserve_exact_zeros=True
        )
        experts.down_proj.data[eid] = quantize_group_symmetric(
            experts.down_proj.data[eid], bits=bits, group_size=group_size, preserve_exact_zeros=True
        )


def _build_all_specs(wave: str) -> List[Dict[str, Any]]:
    """Return benchmark specs filtered by `--wave`."""
    dense_specs: List[Dict[str, Any]] = []
    # Full market-leader shootout across ALL ratios: 48E (25% rm), 32E (50% rm), 24E (62.5%), 16E (75% rm)!
    for keep_k in (32, 48, 16, 24):
        tag = f"{keep_k}e"
        dense_specs.extend([
            {"name": f"dense_{tag}_maple_seq_a", "kind": "dense", "keep_k": keep_k, "selector": "maple", "absorb": False, "wbits": 16},
            {"name": f"dense_{tag}_maple_absorb", "kind": "dense", "keep_k": keep_k, "selector": "maple", "absorb": True, "wbits": 16},
            {"name": f"dense_{tag}_maple_gmerge_abs", "kind": "guard_merge_abs", "keep_k": keep_k, "cos_min": 0.65, "wbits": 16},
            {"name": f"dense_{tag}_reap_a", "kind": "dense", "keep_k": keep_k, "selector": "reap", "absorb": False, "wbits": 16},
            {"name": f"dense_{tag}_freq_a", "kind": "dense", "keep_k": keep_k, "selector": "freq", "absorb": False, "wbits": 16},
            {"name": f"dense_{tag}_ean_a", "kind": "ean", "keep_k": keep_k, "wbits": 16},
            {"name": f"dense_{tag}_hope_a", "kind": "hope", "keep_k": keep_k, "wbits": 16},
            {"name": f"dense_{tag}_fn_prune_a", "kind": "fn_prune", "keep_k": keep_k, "wbits": 16},
            {"name": f"dense_{tag}_msmoe", "kind": "msmoe", "keep_k": keep_k, "wbits": 16},
            {"name": f"dense_{tag}_hcsmoe", "kind": "hcsmoe", "keep_k": keep_k, "wbits": 16},
            {"name": f"dense_{tag}_diep", "kind": "diep", "keep_k": keep_k, "steps": 140, "wbits": 16},
            {"name": f"dpma_{tag}_fast", "kind": "dpma", "keep_k": keep_k, "soft_steps": 120, "hard_steps": 80, "wbits": 16},
        ])

    elastic_fp16_specs: List[Dict[str, Any]] = [
        {"name": "flexnm_64e_11_16_wanda", "kind": "fixed_nm", "keep_k": 64, "keep_n": 11, "sgpt": False, "rw": 0.0, "wbits": 16},
        {"name": "flexnm_plus_11_16_obs", "kind": "blockobs", "keep_n": 11, "rw": 2.0, "recomp": True, "row_rescale": True, "alpha": True, "wbits": 16},
        {"name": "elastic_12bpw_wanda", "kind": "elastic", "budget_bpw": 12.0, "sgpt": False, "rw": 2.0, "wbits": 16, "global_alloc": False},
        {"name": "elastic_glob_12bpw_wanda", "kind": "elastic", "budget_bpw": 12.0, "sgpt": False, "rw": 2.0, "wbits": 16, "global_alloc": True},
        {"name": "flexnm_64e_7_16_wanda", "kind": "fixed_nm", "keep_k": 64, "keep_n": 7, "sgpt": False, "rw": 0.0, "wbits": 16},
        {"name": "flexnm_plus_7_16_obs", "kind": "blockobs", "keep_n": 7, "rw": 2.0, "recomp": True, "row_rescale": True, "alpha": True, "wbits": 16},
        {"name": "elastic_8bpw_wanda", "kind": "elastic", "budget_bpw": 8.0, "sgpt": False, "rw": 2.0, "wbits": 16, "global_alloc": False},
        {"name": "elastic_glob_8bpw_wanda", "kind": "elastic", "budget_bpw": 8.0, "sgpt": False, "rw": 2.0, "wbits": 16, "global_alloc": True},
        {"name": "elastic_glob_8bpw_blockobs", "kind": "elastic", "budget_bpw": 8.0, "sgpt": False, "blockobs": True, "rw": 2.0, "wbits": 16, "global_alloc": True},
        {"name": "elastic_glob_8bpw_rw", "kind": "elastic", "budget_bpw": 8.0, "sgpt": True, "rw": 2.0, "wbits": 16, "global_alloc": True},
        {"name": "flexnm_64e_5_16_wanda", "kind": "fixed_nm", "keep_k": 64, "keep_n": 5, "sgpt": False, "rw": 0.0, "wbits": 16},
        {"name": "flexnm_plus_5_16_obs", "kind": "blockobs", "keep_n": 5, "rw": 2.0, "recomp": True, "row_rescale": True, "alpha": True, "wbits": 16},
        {"name": "hybrid_48e_7_16_wanda", "kind": "fixed_nm", "keep_k": 48, "keep_n": 7, "sgpt": False, "rw": 2.0, "wbits": 16},
        {"name": "elastic_glob_6bpw_wanda", "kind": "elastic", "budget_bpw": 6.0, "sgpt": False, "rw": 2.0, "wbits": 16, "global_alloc": True},
        {"name": "elastic_glob_6bpw_rw", "kind": "elastic", "budget_bpw": 6.0, "sgpt": True, "rw": 2.0, "wbits": 16, "global_alloc": True},
        {"name": "flexnm_64e_3_16_wanda", "kind": "fixed_nm", "keep_k": 64, "keep_n": 3, "sgpt": False, "rw": 0.0, "wbits": 16},
        {"name": "flexnm_plus_3_16_obs", "kind": "blockobs", "keep_n": 3, "rw": 2.0, "recomp": True, "row_rescale": True, "alpha": True, "wbits": 16},
        {"name": "hybrid_32e_7_16_wanda", "kind": "fixed_nm", "keep_k": 32, "keep_n": 7, "sgpt": False, "rw": 2.0, "wbits": 16},
        {"name": "elastic_glob_4bpw_wanda", "kind": "elastic", "budget_bpw": 4.0, "sgpt": False, "rw": 2.0, "wbits": 16, "global_alloc": True},
        {"name": "elastic_glob_4bpw_rw", "kind": "elastic", "budget_bpw": 4.0, "sgpt": True, "rw": 2.0, "wbits": 16, "global_alloc": True},
    ]

    quant_specs: List[Dict[str, Any]] = [
        {"name": "quant_64e_int4_g64", "kind": "dense", "keep_k": 64, "selector": "all", "absorb": False, "wbits": 4},
        {"name": "quant_64e_int2_g64", "kind": "dense", "keep_k": 64, "selector": "all", "absorb": False, "wbits": 2},
        {"name": "quant_32e_maple_int4_g64", "kind": "dense", "keep_k": 32, "selector": "maple", "absorb": False, "wbits": 4},
        {"name": "quant_64e_4_16_int4_g64", "kind": "fixed_nm", "keep_k": 64, "keep_n": 4, "sgpt": False, "rw": 2.0, "wbits": 4},
        {"name": "quant_48e_6_16_int4_g64", "kind": "fixed_nm", "keep_k": 48, "keep_n": 6, "sgpt": False, "rw": 2.0, "wbits": 4},
        {"name": "quant_64e_7_16_int2_g64", "kind": "fixed_nm", "keep_k": 64, "keep_n": 7, "sgpt": False, "rw": 2.0, "wbits": 2},
        {"name": "quant_glob_2_1bpw_int4_w", "kind": "elastic", "budget_bpw": 2.125, "sgpt": False, "rw": 2.0, "wbits": 4, "global_alloc": True},
        {"name": "quant_glob_2_1bpw_int4_obs", "kind": "elastic", "budget_bpw": 2.125, "sgpt": False, "blockobs": True, "rw": 2.0, "wbits": 4, "global_alloc": True},
        {"name": "quant_glob_2_1bpw_int4_rw", "kind": "elastic", "budget_bpw": 2.125, "sgpt": True, "rw": 2.0, "wbits": 4, "global_alloc": True},
        {"name": "quant_glob_3_1bpw_int4_w", "kind": "elastic", "budget_bpw": 3.125, "sgpt": False, "rw": 2.0, "wbits": 4, "global_alloc": True},
    ]

    if wave == "dense":
        return dense_specs
    if wave == "elastic_fp16":
        return elastic_fp16_specs
    if wave == "quant_bpw":
        return quant_specs
    if wave == "reasoning_gate":
        return [
            {"name": "dense_32e_maple_seq_a", "kind": "dense", "keep_k": 32, "selector": "maple", "absorb": False, "wbits": 16},
            {"name": "flexnm_64e_7_16_wanda", "kind": "fixed_nm", "keep_k": 64, "keep_n": 7, "sgpt": False, "rw": 0.0, "wbits": 16},
            {"name": "flexnm_plus_7_16_obs", "kind": "blockobs", "keep_n": 7, "rw": 2.0, "recomp": True, "row_rescale": True, "alpha": True, "wbits": 16},
            {"name": "elastic_glob_8bpw_blockobs", "kind": "elastic", "budget_bpw": 8.0, "sgpt": False, "blockobs": True, "rw": 2.0, "wbits": 16, "global_alloc": True},
            {"name": "elastic_glob_8bpw_wanda", "kind": "elastic", "budget_bpw": 8.0, "sgpt": False, "rw": 2.0, "wbits": 16, "global_alloc": True},
            {"name": "dpma_32e_fast", "kind": "dpma", "keep_k": 32, "soft_steps": 120, "hard_steps": 80, "wbits": 16},
            {"name": "quant_32e_maple_int4_g64", "kind": "dense", "keep_k": 32, "selector": "maple", "absorb": False, "wbits": 4},
            {"name": "quant_glob_2_1bpw_int4_w", "kind": "elastic", "budget_bpw": 2.125, "sgpt": False, "rw": 2.0, "wbits": 4, "global_alloc": True},
        ]
    return dense_specs + elastic_fp16_specs + quant_specs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="allenai/OLMoE-1B-7B-0125-Instruct")
    parser.add_argument("--out-dir", default="/content/maple_all_ratios")
    parser.add_argument("--teacher-cache-dir", default="/content/maple_all_ratios/teacher_layers")
    parser.add_argument("--wave", choices=["dense", "elastic_fp16", "quant_bpw", "reasoning_gate", "all"], default="all")
    parser.add_argument("--with-reasoning", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"all_ratios_{args.wave}.json"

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
    teacher_dom_lp: Optional[Dict[str, List[torch.Tensor]]] = None
    if teacher_lp_path.exists():
        teacher_dom_lp = torch.load(teacher_lp_path, map_location="cpu", weights_only=False)
        log_message(f"Loaded cached teacher_dom_lp from {teacher_lp_path}")
    if existing.get("baseline"):
        baseline_metrics = existing["baseline"]
        if teacher_dom_lp is None:
            log_message("Computing missing teacher_dom_lp on unpruned model for KLD/Top-1...")
            teacher_dom_lp = {}
            ppl_bs_t, _ = pick_auto_eval_batches(device)
            with torch.no_grad():
                for dname, dwins in eval_suite["domain_windows"].items():
                    saved_lp: List[torch.Tensor] = []
                    for start_i in range(0, len(dwins), ppl_bs_t):
                        inp = torch.tensor(dwins[start_i : start_i + ppl_bs_t], dtype=torch.long, device=device)
                        logits = model(input_ids=inp).logits[:, :-1, :].float()
                        log_q = F.log_softmax(logits, dim=-1)
                        for b_off in range(log_q.shape[0]):
                            saved_lp.append(log_q[b_off].to(torch.float16).cpu())
                    teacher_dom_lp[dname] = saved_lp
            torch.save(teacher_dom_lp, teacher_lp_path)
            log_message(f"Saved teacher_dom_lp to {teacher_lp_path}")
    else:
        baseline_metrics, teacher_dom_lp = evaluate_full_benchmark(
            model, tokenizer, eval_suite, None, device, ppl_batch_size=2, mcq_batch_size=4
        )
        if teacher_dom_lp is not None:
            torch.save(teacher_dom_lp, teacher_lp_path)
        baseline_metrics["wt2_1024"] = compute_wt2_1024(model, tokenizer, device)
        if args.with_reasoning:
            baseline_metrics["extended"] = evaluate_reasoning_and_dpma_extras(model, tokenizer, ext_data, device)
        log_message(f"BASELINE 64E: WT2_1024={baseline_metrics['wt2_1024']} | MCQ={baseline_metrics['avg_mcq']}% | ext={baseline_metrics.get('extended')}")
        report_path.write_text(
            json.dumps({"model_id": args.model_id, "wave": args.wave, "baseline": baseline_metrics, "results": []}, indent=2),
            encoding="utf-8",
        )

    teacher_layer_paths = save_teacher_layers_to_disk(model, Path(args.teacher_cache_dir))
    # Preserve original OlmoeSparseMoeBlock modules so DPMA/Absorb wrappers never leak across runs!
    orig_mlps: List[nn.Module] = [layer.mlp for layer in model.model.layers]
    cal_seqs = _build_balanced_65k_calibration(tokenizer, eval_suite["forbidden_13grams"])
    cos, sin, causal = _build_position_and_mask(model, len(cal_seqs[0]), device, load_dtype)
    # Match verified resid_ghost_v2 alpha settings (WT2_1024=24.23) instead of tighter 0.01/[0.50,1.70].
    comp_cfg = SequentialCompConfig(alpha_ridge_frac=0.005, alpha_min=0.45, alpha_max=1.85)

    # Precompute global cross-layer teacher N:M error curves once (used by `global_alloc=True`).
    active_specs = _build_all_specs(args.wave)
    global_curves_all: Optional[np.ndarray] = None
    if any(spec.get("global_alloc") for spec in active_specs):
        log_message("Precomputing global cross-layer error curves (16 x 64 = 1,024 experts)...")
        curve_list: List[np.ndarray] = []
        cur_p = [model.model.embed_tokens(torch.tensor([s], dtype=torch.long, device=device))[0].detach().cpu() for s in cal_seqs]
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
            curves_l, _, _ = estimate_expert_nm_error_curves(
                layer, mi_p, num_experts=num_experts, top_k=top_k, device=device, dtype=load_dtype,
                candidate_levels=DEFAULT_ELASTIC_LEVELS, group_m=16, router_weight_power=2.0,
            )
            # Normalize per layer relative to total layer output energy so early & late layers
            # compete on fractional residual error rather than raw hidden norm growth!
            layer_energy = max(float(curves_l[:, 0].sum()), 1e-8)
            curve_list.append(curves_l / layer_energy)
            cur_p = nxt_p
            del mi_p, nxt_p
            gc.collect()
            torch.cuda.empty_cache()
        global_curves_all = np.concatenate(curve_list, axis=0)
        log_message(f"Precomputed global_curves_all shape={global_curves_all.shape}")

    report: Dict[str, Any] = {
        "model_id": args.model_id,
        "wave": args.wave,
        "baseline": baseline_metrics,
        "results": list(existing.get("results", [])),
    }

    if args.wave == "reasoning_gate" and not existing.get("kernel_benchmarks"):
        k_bench: Dict[str, Any] = {}
        try:
            k_bench["2048x2048_7_16"] = benchmark_flexnm_cuda(2048, 2048, keep_n=7)
            k_bench["1024x2048_7_16"] = benchmark_flexnm_cuda(1024, 2048, keep_n=7)
        except (RuntimeError, ImportError, OSError) as exc:
            k_bench["degraded_signals"] = [f"triton_bench_failed:{exc}"]
        report["kernel_benchmarks"] = k_bench
        log_message(f"KERNEL BENCHMARKS: {k_bench}")

    for spec in active_specs:
        if spec["name"] in done_names:
            continue
        t0 = time.time()
        for li, orig_mlp in enumerate(orig_mlps):
            model.model.layers[li].mlp = orig_mlp
        restore_model_from_disk(model, teacher_layer_paths, num_experts, device, load_dtype)
        cur_t = [model.model.embed_tokens(torch.tensor([s], dtype=torch.long, device=device))[0].detach().cpu() for s in cal_seqs]
        cur_s = list(cur_t)
        all_levels_used: List[int] = []
        wbits = int(spec["wbits"])
        meta_mode = "dense" if spec["kind"] in ("dense", "dpma", "ean", "hope", "fn_prune", "msmoe", "hcsmoe", "diep", "guard_merge_abs") else "bitmap"

        global_plan: Optional[List[int]] = None
        if spec["kind"] == "elastic" and spec.get("global_alloc") and global_curves_all is not None:
            min_groups = [(list(range(l * num_experts, (l + 1) * num_experts)), top_k) for l in range(num_layers)]
            global_plan, _ = solve_elastic_expert_allocation(
                global_curves_all,
                budget_bpw_total=float(spec["budget_bpw"]),
                candidate_levels=DEFAULT_ELASTIC_LEVELS,
                group_m=16,
                weight_bits=wbits,
                quant_group_size=64,
                metadata_mode="bitmap",
                min_kept_per_group=min_groups,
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

            if spec["kind"] == "dense":
                keep_k = int(spec["keep_k"])
                if keep_k < num_experts:
                    stats, _ = _profile_layer_on_inputs(layer, mi_l, num_experts, top_k, False, device, load_dtype)
                    sel_name = str(spec["selector"])
                    method = "freq" if sel_name == "freq" else ("reap_mean" if sel_name == "reap" else "maple_v2_gram")
                    keep_idx = solve_layer_pruning(stats, target_experts=keep_k, method=method).keep_indices
                    if spec["absorb"]:
                        _apply_closed_form_absorb_wrapper(layer, keep_idx, stats.gram[0], num_experts, top_k, device, load_dtype)
                    else:
                        _slice_experts_and_gate_inplace(layer, keep_idx, device, slice_gate=True)
                        _apply_alpha_inplace(layer, mi_l, tg_l, top_k, comp_cfg, device, load_dtype)
                _quantize_all_experts_inplace(layer, bits=wbits, group_size=64)
                all_levels_used.extend([16] * keep_k + [0] * (num_experts - keep_k))

            elif spec["kind"] == "ean":
                keep_k = int(spec["keep_k"])
                _, _, ean_scores = compute_expert_repr_and_freq(layer, mi_l, num_experts, top_k, device, load_dtype)
                keep_idx = sorted(int(i) for i in np.argsort(-ean_scores)[:keep_k].tolist())
                _slice_experts_and_gate_inplace(layer, keep_idx, device, slice_gate=True)
                _apply_alpha_inplace(layer, mi_l, tg_l, top_k, comp_cfg, device, load_dtype)
                all_levels_used.extend([16] * keep_k + [0] * (num_experts - keep_k))

            elif spec["kind"] == "hope":
                keep_k = int(spec["keep_k"])
                _, hope_f_mat = _profile_layer_on_inputs(layer, mi_l, num_experts, top_k, False, device, load_dtype)
                keep_idx, _, _ = solve_hope_slsqp_qp(hope_f_mat, num_prune=num_experts - keep_k)
                _slice_experts_and_gate_inplace(layer, keep_idx, device, slice_gate=True)
                _apply_alpha_inplace(layer, mi_l, tg_l, top_k, comp_cfg, device, load_dtype)
                all_levels_used.extend([16] * keep_k + [0] * (num_experts - keep_k))

            elif spec["kind"] == "fn_prune":
                keep_k = int(spec["keep_k"])
                consumer_gamma, consumer_eps = _get_consumer_norm_weight(model, li)
                _, _, fn_scores, _ = profile_layer_fn_and_euclid(
                    layer, aa_l, mi_l, consumer_gamma, consumer_eps, num_experts, top_k, device, load_dtype
                )
                keep_idx = solve_fn_independent_keep(fn_scores, target_experts=keep_k)
                _slice_experts_and_gate_inplace(layer, keep_idx, device, slice_gate=True)
                _apply_alpha_inplace(layer, mi_l, tg_l, top_k, comp_cfg, device, load_dtype)
                all_levels_used.extend([16] * keep_k + [0] * (num_experts - keep_k))

            elif spec["kind"] == "msmoe":
                keep_k = int(spec["keep_k"])
                repr_unit, counts, _ = compute_expert_repr_and_freq(layer, mi_l, num_experts, top_k, device, load_dtype)
                clusters = build_msmoe_clusters(repr_unit, counts, keep_k=keep_k)
                merge_experts_inplace_from_clusters(layer, clusters, counts, device, load_dtype)
                all_levels_used.extend([16] * keep_k + [0] * (num_experts - keep_k))

            elif spec["kind"] == "hcsmoe":
                keep_k = int(spec["keep_k"])
                repr_unit, counts, _ = compute_expert_repr_and_freq(layer, mi_l, num_experts, top_k, device, load_dtype)
                clusters = build_hcsmoe_clusters(repr_unit, keep_k=keep_k)
                merge_experts_inplace_from_clusters(layer, clusters, counts, device, load_dtype)
                all_levels_used.extend([16] * keep_k + [0] * (num_experts - keep_k))

            elif spec["kind"] == "diep":
                keep_k = int(spec["keep_k"])
                keep_idx = solve_diep_pruning_layer(
                    layer, mi_l, keep_budget_k=keep_k, num_experts=num_experts, top_k=top_k,
                    device=device, dtype=load_dtype, steps=int(spec.get("steps", 140)),
                )
                _slice_experts_and_gate_inplace(layer, keep_idx, device, slice_gate=True)
                all_levels_used.extend([16] * keep_k + [0] * (num_experts - keep_k))

            elif spec["kind"] == "guard_merge_abs":
                keep_k = int(spec["keep_k"])
                stats, _ = _profile_layer_on_inputs(layer, mi_l, num_experts, top_k, False, device, load_dtype)
                repr_unit, counts, _ = compute_expert_repr_and_freq(layer, mi_l, num_experts, top_k, device, load_dtype)
                keep_idx = solve_layer_pruning(stats, target_experts=keep_k, method="maple_v2_gram").keep_indices
                keep_set = set(keep_idx)
                clusters_map: Dict[int, List[int]] = {k_id: [k_id] for k_id in keep_idx}
                targets, gains = fit_closed_form_router_absorb(stats.gram[0], keep_idx, num_experts=num_experts)
                for eid in range(num_experts):
                    if eid not in keep_set:
                        clusters_map[int(targets[eid])].append(eid)
                clusters = [clusters_map[k_id] for k_id in keep_idx]
                merge_experts_inplace_from_clusters(
                    layer, clusters, counts, device, load_dtype,
                    min_merge_cosine=float(spec.get("cos_min", 0.65)), repr_unit=repr_unit,
                    keep_orig_gate=True,
                )
                fwd_mat = torch.zeros((num_experts, num_experts), dtype=torch.float32)
                for eid in range(num_experts):
                    fwd_mat[eid, int(targets[eid])] = float(gains[eid])
                layer.mlp = DPMAMoeWrapper(layer.mlp, keep_idx, fwd_mat, top_k=top_k).to(device)
                all_levels_used.extend([16] * keep_k + [0] * (num_experts - keep_k))

            elif spec["kind"] == "dpma":
                dpma_cfg = DPMAConfig(
                    compression_ratio=1.0 - float(spec["keep_k"]) / float(num_experts),
                    soft_steps=int(spec["soft_steps"]),
                    hard_steps=int(spec["hard_steps"]),
                )
                keep_idx, fwd_mat, _ = apply_dpma_forward_to_layer(
                    layer, mi_l, keep_budget_k=int(spec["keep_k"]), num_experts=num_experts,
                    top_k=top_k, device=device, dtype=load_dtype, cfg=dpma_cfg, max_calib_tokens=1024,
                )
                _slice_experts_and_gate_inplace(layer, keep_idx, device, slice_gate=False)
                layer.mlp = DPMAMoeWrapper(layer.mlp, keep_idx, fwd_mat, top_k=top_k).to(device)
                all_levels_used.extend([16] * int(spec["keep_k"]) + [0] * (num_experts - int(spec["keep_k"])))

            elif spec["kind"] == "blockobs":
                keep_n = int(spec["keep_n"])
                apply_maple_flexnm_plus_layer(
                    layer, mi_l, num_experts=num_experts, top_k=top_k, device=device, dtype=load_dtype,
                    keep_n=keep_n, router_weight_power=float(spec.get("rw", 2.0)),
                    ridge_frac=float(spec.get("ridge_frac", 0.02)),
                    apply_row_rescale=bool(spec.get("row_rescale", True)),
                    recompute_down_hessian=bool(spec.get("recomp", True)),
                )
                if spec.get("alpha", True):
                    _apply_alpha_inplace(layer, mi_l, tg_l, top_k, comp_cfg, device, load_dtype)
                all_levels_used.extend([keep_n] * num_experts)

            elif spec["kind"] == "fixed_nm":
                keep_k = int(spec["keep_k"])
                keep_n = int(spec["keep_n"])
                if keep_k < num_experts:
                    stats, _ = _profile_layer_on_inputs(layer, mi_l, num_experts, top_k, False, device, load_dtype)
                    keep_set = set(solve_layer_pruning(stats, target_experts=keep_k, method="maple_v2_gram").keep_indices)
                    per_exp_levels = [keep_n if eid in keep_set else 0 for eid in range(num_experts)]
                else:
                    per_exp_levels = [keep_n] * num_experts
                apply_mixed_nm_and_quant_to_layer(
                    layer, mi_l, per_exp_levels, top_k=top_k, device=device, dtype=load_dtype,
                    group_m=16, use_sparsegpt=bool(spec["sgpt"]), router_weight_power=float(spec["rw"]),
                    recompute_down_hessian=bool(spec["sgpt"] or spec.get("blockobs", False)),
                    quant_bits=wbits, quant_group_size=64,
                    use_blockobs=bool(spec.get("blockobs", False)),
                )
                _apply_alpha_inplace(layer, mi_l, tg_l, top_k, comp_cfg, device, load_dtype)
                all_levels_used.extend(per_exp_levels)

            elif spec["kind"] == "elastic":
                if global_plan is not None:
                    per_exp_levels = global_plan[li * num_experts : (li + 1) * num_experts]
                else:
                    curves, _, _ = estimate_expert_nm_error_curves(
                        layer, mi_l, num_experts=num_experts, top_k=top_k, device=device, dtype=load_dtype,
                        candidate_levels=DEFAULT_ELASTIC_LEVELS, group_m=16, router_weight_power=float(spec["rw"]),
                    )
                    per_exp_levels, _ = solve_elastic_expert_allocation(
                        curves, budget_bpw_total=float(spec["budget_bpw"]),
                        candidate_levels=DEFAULT_ELASTIC_LEVELS, group_m=16,
                        weight_bits=wbits, quant_group_size=64, metadata_mode="bitmap",
                        min_kept_per_group=[(list(range(num_experts)), top_k)],
                    )
                apply_mixed_nm_and_quant_to_layer(
                    layer, mi_l, per_exp_levels, top_k=top_k, device=device, dtype=load_dtype,
                    group_m=16, use_sparsegpt=bool(spec["sgpt"]), router_weight_power=float(spec["rw"]),
                    recompute_down_hessian=bool(spec["sgpt"] or spec.get("blockobs", False)),
                    quant_bits=wbits, quant_group_size=64,
                    use_blockobs=bool(spec.get("blockobs", False)),
                )
                _apply_alpha_inplace(layer, mi_l, tg_l, top_k, comp_cfg, device, load_dtype)
                all_levels_used.extend(per_exp_levels)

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

        acct = compute_exact_mlp_bpw(
            all_levels_used, orig_experts_total=num_layers * num_experts, group_m=16,
            weight_bits=wbits, quant_group_size=64, metadata_mode=meta_mode,
        )
        build_sec = round(time.time() - t0, 1)
        ppl_bs, mcq_bs = pick_auto_eval_batches(device)
        metrics, _ = evaluate_full_benchmark(
            model, tokenizer, eval_suite, teacher_dom_lp, device, ppl_batch_size=ppl_bs, mcq_batch_size=mcq_bs
        )
        metrics["wt2_1024"] = compute_wt2_1024(model, tokenizer, device)
        if args.with_reasoning:
            metrics["extended"] = evaluate_reasoning_and_dpma_extras(model, tokenizer, ext_data, device)

        row = {
            "name": spec["name"],
            "kind": spec["kind"],
            "wbits": wbits,
            "bpw_total": acct.effective_mlp_bpw,
            "mlp_pct_fp16": round(acct.mlp_ratio_vs_fp16 * 100.0, 2),
            "kept_expert_pct": round(acct.kept_expert_frac * 100.0, 2),
            "avg_nnz_pct": round(acct.avg_nnz_frac * 100.0, 2),
            "meta_bpw": acct.metadata_bpw,
            "scale_bpw": acct.scale_bpw,
            "build_sec": build_sec,
            **metrics,
        }
        report["results"].append(row)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        log_message(
            f"  {row['name']:26s} | bpw={row['bpw_total']:5.3f} ({row['mlp_pct_fp16']:5.1f}% FP16) "
            f"| WT2_1024={row['wt2_1024']:6.2f} | domPPL={row['avg_dom_ppl']:6.2f} | KLD={row['avg_dom_kld']:.3f} "
            f"| MCQ={row['avg_mcq']:5.2f}% | ext={row.get('extended')} | build={build_sec:.1f}s"
        )


if __name__ == "__main__":
    main()
