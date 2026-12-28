"""Unified MAPLE v2 CLI: architecture-agnostic MoE pruning, verification, and comparison.

Replaces scattered one-off scripts with one clean entry point (`maple-v2`) that operates
on any architecture exporting standard `LayerProfileStats` `.npz` files (Inkling-2-Mini,
Qwen4-35B-A3B, Gemma 4, DeepSeek-Coder-V2-Lite, Mixtral, and custom HF MoE models).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from maple_baselines_hope import refine_subset_2opt, solve_best_bqp_hybrid, solve_hope_slsqp_qp
from maple_export_hf_universal import write_universal_manifest
from maple_v2_solver import build_normalized_gram, load_layer_stats_npz, solve_layer_pruning
from maple_v3_allocator import compute_layer_error_curves, optimize_nonuniform_allocation
from maple_v4_joint_optimizer import build_joint_choices_from_stats, solve_joint_kb_knapsack_dp

SUPPORTED_METHODS = (
    "freq",
    "reap_mean",
    "reap_mass",
    "la_reap_mean",
    "la_reap_mass",
    "la_reap_hybrid",
    "maple_v2_gram",
    "maple_v2_ridge",
)

SUPPORTED_BACKENDS = {
    "inkling2_loop": "engine/colab_inkling_maple_v2.py -> colab_inkling_distill_export.py -> colab_inkling_export_gguf.py",
    "qwen4exp": "engine/colab_qwen4_maple_v2.py (layer-wise streaming exact Gram/REAP profiler)",
    "generic_npz": "Any MoE exporting FP64 [P, E, E] gated output Gram stats via save_layer_stats_npz()",
}


def cmd_info(_args: argparse.Namespace) -> int:
    print("MAPLE v2 Universal MoE Compression Engine")
    print("Core pipeline: Output-Gram Schur/OBD Pruning -> Joint Forward-KL + Block-Scale QAT -> Prune-First GGUF")
    print("\nSupported pruning methods:")
    for method in SUPPORTED_METHODS:
        print(f"  - {method}")
    print("\nRegistered architecture backends:")
    for arch, detail in SUPPORTED_BACKENDS.items():
        print(f"  - {arch}: {detail}")
    return 0


def cmd_solve(args: argparse.Namespace) -> int:
    stats_list = load_layer_stats_npz(args.stats)
    keep_map: Dict[str, List[int]] = {}
    alpha_map: Dict[str, List[float]] = {}
    raw_errs: List[float] = []
    comp_errs: List[float] = []

    for layer_stats in stats_list:
        result = solve_layer_pruning(
            layer_stats,
            target_experts=args.target_k,
            method=args.method,
            normalize_passes=not args.no_pass_norm,
            ridge_lambda=args.ridge_lambda,
            alpha_min=args.alpha_min,
            alpha_max=args.alpha_max,
        )
        keep_map[str(layer_stats.layer_idx)] = [int(i) for i in result.keep_indices]
        alpha_map[str(layer_stats.layer_idx)] = [round(float(a), 6) for a in result.alpha_scales]
        raw_errs.append(float(result.relative_error_raw))
        comp_errs.append(float(result.relative_error_comp))

    out_map = Path(args.out_map)
    out_map.parent.mkdir(parents=True, exist_ok=True)
    out_map.write_text(json.dumps(keep_map, indent=2), encoding="utf-8")

    if args.out_alphas:
        out_alphas = Path(args.out_alphas)
        out_alphas.parent.mkdir(parents=True, exist_ok=True)
        out_alphas.write_text(json.dumps(alpha_map, indent=2), encoding="utf-8")

    mean_raw = sum(raw_errs) / max(1, len(raw_errs))
    mean_comp = sum(comp_errs) / max(1, len(comp_errs))
    print(
        f"[maple-v2 solve] method={args.method} k={args.target_k} layers={len(stats_list)} "
        f"mean_gram_err_raw={mean_raw:.5f} mean_gram_err_comp={mean_comp:.5f} -> {out_map}"
    )
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    stats_list = load_layer_stats_npz(args.stats)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    k_values = [int(k.strip()) for k in args.k_values.split(",") if k.strip()]

    print(f"[maple-v2 compare] stats={args.stats} layers={len(stats_list)} experts={stats_list[0].num_experts}")
    for target_k in k_values:
        print(f"\n=== k={target_k} ===")
        maple_layer_errs: Dict[int, float] = {}
        reap_layer_errs: Dict[int, float] = {}
        rows = []
        for method in methods:
            errs = {}
            for layer_stats in stats_list:
                res = solve_layer_pruning(
                    layer_stats,
                    target_experts=target_k,
                    method=method,
                    normalize_passes=not args.no_pass_norm,
                    ridge_lambda=args.ridge_lambda,
                )
                err = float(res.relative_error_comp if method == "maple_v2_ridge" else res.relative_error_raw)
                errs[layer_stats.layer_idx] = err
            mean_err = sum(errs.values()) / max(1, len(errs))
            rows.append((mean_err, method, errs))
            if method == "maple_v2_ridge":
                maple_layer_errs = errs
            elif method == "reap_mean":
                reap_layer_errs = errs
        rows.sort(key=lambda item: item[0])
        for mean_err, method, _ in rows:
            print(f"  {method:18s} | mean_gram_err={mean_err:.5f}")
        if maple_layer_errs and reap_layer_errs:
            wins = sum(1 for li in maple_layer_errs if maple_layer_errs[li] < reap_layer_errs[li])
            print(f"  -> maple_v2_ridge beats reap_mean on {wins}/{len(maple_layer_errs)} layers")
    return 0


def cmd_verify_map(args: argparse.Namespace) -> int:
    raw = json.loads(Path(args.map).read_text(encoding="utf-8"))
    errors: List[str] = []
    for layer_key, indices in raw.items():
        if len(indices) != args.expected_k:
            errors.append(f"layer {layer_key}: len={len(indices)} != expected_k={args.expected_k}")
        if len(set(indices)) != len(indices):
            errors.append(f"layer {layer_key}: duplicate expert indices found")
        out_of_bounds = [idx for idx in indices if idx < 0 or idx >= args.num_experts]
        if out_of_bounds:
            errors.append(f"layer {layer_key}: out-of-bounds indices {out_of_bounds[:5]}")
    if errors:
        print("[maple-v2 verify-map] FAILED:")
        for err in errors[:20]:
            print(f"  - {err}")
        return 1
    print(f"[maple-v2 verify-map] OK: {len(raw)} layers, exact k={args.expected_k}/{args.num_experts}, zero duplicates")
    return 0


def cmd_allocate(args: argparse.Namespace) -> int:
    stats_list = load_layer_stats_npz(args.stats)
    res = optimize_nonuniform_allocation(
        stats_list=stats_list,
        avg_target_k=args.avg_k,
        k_min=args.k_min,
        k_max=args.k_max,
        step=args.step,
        method=args.method,
        use_pass_count_weighting=not args.equal_layer_weights,
        normalize_passes=not args.no_pass_norm,
        ridge_lambda=args.ridge_lambda,
    )
    out_map = Path(args.out_map)
    out_map.parent.mkdir(parents=True, exist_ok=True)
    out_map.write_text(json.dumps({str(k): v for k, v in sorted(res.keep_maps.items())}, indent=2), encoding="utf-8")
    budgets = [res.layer_budgets[i] for i in sorted(res.layer_budgets)]
    print(
        f"[maple-v3 allocate] method={res.method} avg_k={args.avg_k} total={res.total_budget} "
        f"uniform_err={res.uniform_weighted_error:.5f} -> nonunif_err={res.nonuniform_weighted_error:.5f} "
        f"(drop={res.error_reduction_pct:.1f}%) min={min(budgets)} max={max(budgets)} -> {out_map}"
    )
    print(f"  per-layer budgets: {budgets}")
    return 0


def cmd_joint_alloc(args: argparse.Namespace) -> int:
    stats_list = load_layer_stats_npz(args.stats)
    candidate_ks = list(range(args.k_min, args.k_max + 1, args.step))
    bit_widths = [float(b.strip()) for b in args.bits.split(",") if b.strip()]
    error_curves, keep_cache = compute_layer_error_curves(
        stats_list=stats_list,
        candidate_ks=candidate_ks,
        method="maple_v2_gram",
        normalize_passes=not args.no_pass_norm,
    )
    choices = build_joint_choices_from_stats(
        error_curves=error_curves,
        params_per_expert=args.params_per_expert,
        bit_widths=bit_widths,
        num_total_experts=stats_list[0].num_experts,
        default_quant_scale=args.quant_scale,
    )
    layer_weights = {
        st.layer_idx: (1.0 if args.equal_layer_weights else float(st.num_passes))
        for st in stats_list
    }
    target_bytes = int(args.budget_gb * 1e9)
    joint_res = solve_joint_kb_knapsack_dp(
        layer_choices=choices,
        byte_budget=target_bytes,
        layer_weights=layer_weights,
        budget_unit_bytes=max(1024 * 1024, target_bytes // 1500),
    )
    out_obj = {
        "byte_budget": target_bytes,
        "total_bytes_used": joint_res.total_bytes_used,
        "optimal_objective": round(joint_res.optimal_objective, 6),
        "plan": {
            str(li): {
                "k": c.num_experts,
                "bits": c.bit_width,
                "mb": round(c.byte_cost / 1e6, 2),
                "prune_err": round(c.prune_error, 5),
                "quant_err": round(c.quant_error, 5),
                "keep_indices": keep_cache[li][c.num_experts],
            }
            for li, c in sorted(joint_res.choices.items())
        },
        "llama_quantize_tensor_types": joint_res.llama_quantize_tensor_types,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    summary = [(joint_res.choices[li].num_experts, joint_res.choices[li].bit_width) for li in sorted(joint_res.choices)]
    print(
        f"[maple-v4 joint-alloc] budget={args.budget_gb:.2f}GB used={joint_res.total_bytes_used/1e9:.3f}GB "
        f"obj={joint_res.optimal_objective:.5f} -> {out_path}"
    )
    print(f"  (k, bits) per layer: {summary}")
    return 0


def cmd_export_manifest(args: argparse.Namespace) -> int:
    raw = json.loads(Path(args.map).read_text(encoding="utf-8"))
    # Accept either simple {layer: [indices]} or MAPLE v4 joint plan {"plan": {layer: {"keep_indices": ..., "bits": ...}}}.
    layer_bits: Dict[int, float] = {}
    if isinstance(raw, dict) and "plan" in raw and isinstance(raw["plan"], dict):
        keep_map = {int(k): [int(x) for x in v["keep_indices"]] for k, v in raw["plan"].items()}
        layer_bits = {int(k): float(v["bits"]) for k, v in raw["plan"].items() if "bits" in v}
    else:
        keep_map = {int(k): [int(x) for x in v] for k, v in raw.items()}

    out = write_universal_manifest(
        out_path=args.out_manifest,
        model_id=args.model_id,
        num_experts_orig=args.num_experts_orig,
        keep_map=keep_map,
        layer_bits=layer_bits if layer_bits else None,
        default_quant_format=args.quant_format,
    )
    print(f"[maple export-manifest] wrote universal vLLM/SGLang/TRT-LLM/MLX/GGUF manifest -> {out}")
    return 0


def cmd_compare_hope(args: argparse.Namespace) -> int:
    stats_list = load_layer_stats_npz(args.stats)
    for target_k in [int(k.strip()) for k in args.k_values.split(",") if k.strip()]:
        slsqp_raw_errs = []
        slsqp_2opt_errs = []
        rg_2opt_errs = []
        hybrid_errs = []
        for layer_stats in stats_list:
            gram, total_e = build_normalized_gram(layer_stats, normalize_passes=True)
            num_prune = layer_stats.num_experts - target_k
            k_sr, o_sr, _ = solve_hope_slsqp_qp(gram, num_prune=num_prune, maxiter=200)
            _, o_s2 = refine_subset_2opt(gram, k_sr)
            rg_res = solve_layer_pruning(layer_stats, target_experts=target_k, method="maple_v2_gram", normalize_passes=True)
            _, o_hyb, _ = solve_best_bqp_hybrid(gram, num_prune=num_prune, maxiter=200)
            slsqp_raw_errs.append(o_sr / total_e)
            slsqp_2opt_errs.append(o_s2 / total_e)
            rg_2opt_errs.append(rg_res.relative_error_raw)
            hybrid_errs.append(o_hyb / total_e)
        print(
            f"k={target_k:3d} | HOPE-SLSQP(raw)={sum(slsqp_raw_errs)/len(stats_list):.5f} "
            f"| SLSQP+2opt={sum(slsqp_2opt_errs)/len(stats_list):.5f} "
            f"| MAPLE-RG+2opt={sum(rg_2opt_errs)/len(stats_list):.5f} "
            f"| Hybrid={sum(hybrid_errs)/len(stats_list):.5f}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="maple-v2", description="MAPLE v2 universal MoE pruning and recovery CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="List supported methods and architecture backends")
    p_info.set_defaults(func=cmd_info)

    p_solve = sub.add_parser("solve", help="Solve optimal expert subset for one stats.npz file")
    p_solve.add_argument("--stats", required=True)
    p_solve.add_argument("--target-k", type=int, required=True)
    p_solve.add_argument("--method", choices=SUPPORTED_METHODS, default="maple_v2_ridge")
    p_solve.add_argument("--ridge-lambda", type=float, default=1e-3)
    p_solve.add_argument("--alpha-min", type=float, default=0.75)
    p_solve.add_argument("--alpha-max", type=float, default=1.35)
    p_solve.add_argument("--no-pass-norm", action="store_true")
    p_solve.add_argument("--out-map", required=True)
    p_solve.add_argument("--out-alphas", default="")
    p_solve.set_defaults(func=cmd_solve)

    p_cmp = sub.add_parser("compare", help="Head-to-head Gram error comparison across pruning baselines")
    p_cmp.add_argument("--stats", required=True)
    p_cmp.add_argument("--k-values", default="64,80,96")
    p_cmp.add_argument("--methods", default="reap_mean,la_reap_hybrid,freq,reap_mass,maple_v2_gram,maple_v2_ridge")
    p_cmp.add_argument("--ridge-lambda", type=float, default=1e-3)
    p_cmp.add_argument("--no-pass-norm", action="store_true")
    p_cmp.set_defaults(func=cmd_compare)

    p_ver = sub.add_parser("verify-map", help="Validate expert map JSON shape, uniqueness, and bounds")
    p_ver.add_argument("--map", required=True)
    p_ver.add_argument("--expected-k", type=int, required=True)
    p_ver.add_argument("--num-experts", type=int, required=True)
    p_ver.set_defaults(func=cmd_verify_map)

    p_alloc = sub.add_parser("allocate", help="MAPLE v3 exact DP non-uniform cross-layer expert budget allocator")
    p_alloc.add_argument("--stats", required=True)
    p_alloc.add_argument("--avg-k", type=int, required=True)
    p_alloc.add_argument("--k-min", type=int, default=32)
    p_alloc.add_argument("--k-max", type=int, default=112)
    p_alloc.add_argument("--step", type=int, default=8)
    p_alloc.add_argument("--method", choices=SUPPORTED_METHODS, default="maple_v2_gram")
    p_alloc.add_argument("--ridge-lambda", type=float, default=1e-3)
    p_alloc.add_argument("--equal-layer-weights", action="store_true")
    p_alloc.add_argument("--no-pass-norm", action="store_true")
    p_alloc.add_argument("--out-map", required=True)
    p_alloc.set_defaults(func=cmd_allocate)

    p_joint = sub.add_parser("joint-alloc", help="MAPLE v4 exact joint (k_l, b_l) byte-budget DP optimizer")
    p_joint.add_argument("--stats", required=True)
    p_joint.add_argument("--budget-gb", type=float, required=True)
    p_joint.add_argument("--params-per-expert", type=int, required=True)
    p_joint.add_argument("--k-min", type=int, default=32)
    p_joint.add_argument("--k-max", type=int, default=120)
    p_joint.add_argument("--step", type=int, default=8)
    p_joint.add_argument("--bits", default="2.0,2.5,3.0,4.0")
    p_joint.add_argument("--quant-scale", type=float, default=0.85)
    p_joint.add_argument("--equal-layer-weights", action="store_true")
    p_joint.add_argument("--no-pass-norm", action="store_true")
    p_joint.add_argument("--out-json", required=True)
    p_joint.set_defaults(func=cmd_joint_alloc)

    p_exp = sub.add_parser("export-manifest", help="Emit universal vLLM/SGLang/TRT-LLM/MLX/GGUF deployment manifest")
    p_exp.add_argument("--map", required=True)
    p_exp.add_argument("--model-id", required=True)
    p_exp.add_argument("--num-experts-orig", type=int, required=True)
    p_exp.add_argument("--quant-format", default="MXFP4", choices=["MXFP4", "NVFP4", "FP8_DYNAMIC", "INT4"])
    p_exp.add_argument("--out-manifest", required=True)
    p_exp.set_defaults(func=cmd_export_manifest)

    p_hope = sub.add_parser("compare-hope", help="Compare faithful AWS HOPE SLSQP BQP vs MAPLE RG+2opt on signed Gram")
    p_hope.add_argument("--stats", required=True)
    p_hope.add_argument("--k-values", default="64,80,96")
    p_hope.set_defaults(func=cmd_compare_hope)

    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
