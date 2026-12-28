"""Fast Breakthrough Shootout: `MAPLE-Sparse24` (50% NNZ) + `MAPLE-FlexE` + `MAPLE-GateLS` (Dense 32E).

Calibrates on a balanced, strictly 13-gram-decontaminated `65k`-token corpus
(`50% allenai/c4 + 25% python_code + 25% gsm8k_math`) so rare code/math/prose
directions are ALL faithfully represented.

Two strictly separated exact-50% zero-training tracks on `allenai/OLMoE-1B-7B-0125-Instruct`:
  TRACK A (Hardware `2:4` / `50%` NNZ Sparsity, ALL `64E x 1024` intact, `0.000%` dropped experts):
    1. `wanda_24_bal`              : Faithful `Wanda 2:4` semi-structured baseline
    2. `sparsegpt_24_bal`          : Faithful `SparseGPT 2:4` local teacher Hessian
    3. `maple_sgpt_24_seq_a`       : **NEW** Sequential `SparseGPT 2:4` + per-expert `alpha_e`!
    4. `maple_sgpt_50u_seq_a`      : Sequential `SparseGPT 50%` unstructured + `alpha_e` (upper floor!)
  TRACK B (Pure Dense Zero-Mask `50.0%` MLP Tensor Pruning, `512` total experts across 16 layers):
    5. `maple_32e_bal_seq_a`       : Balanced `65k` `MAPLE-Seq` (`32E` uniform + `alpha_e`)
    6. `maple_flex_gentle_bal_a`   : `dKLD`-weighted `FlexE` (`42..24`, sum `512`) + `alpha_e`
    7. `maple_flex_steep_bal_a`    : Steeper `FlexE` (`48..20`, sum `512`) + `alpha_e`
    8. `maple_32e_bal_gatels_r2`   : `32E` + closed-form `MAPLE-GateLS` router refit (`0%` extra!)
    9. `maple_flex_gentle_gls_r2`  : `FlexE` (`42..24`) + `MAPLE-GateLS` router refit (`0%` extra!)
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from colab_maple_fn_novice_shootout import _apply_alpha_inplace, _slice_keep_experts_inplace, compute_wt2_1024
from colab_maple_gatels_shootout import FLEXE_GENTLE_16, FLEXE_STEEP_16, apply_gatels_router_refit
from colab_maple_outbasis_and_sparse24 import apply_sparsity_to_layer
from colab_maple_resid_ghost_v2 import pick_auto_eval_batches
from colab_maple_shared_basis_shootout import build_c4_calibration
from colab_maple_zero_train_suite import (
    _build_position_and_mask,
    _olmoe_layer_forward_components,
    _profile_layer_on_inputs,
    build_calibration_corpora,
    evaluate_full_benchmark,
    load_eval_suite,
    log_message,
    restore_model_from_disk,
    save_teacher_layers_to_disk,
)
from maple_seq_compensate import SequentialCompConfig
from maple_v2_solver import solve_layer_pruning


def _build_balanced_65k_calibration(tokenizer: Any, forbidden: set[tuple[str, ...]]) -> List[List[int]]:
    """50% C4 web prose + 25% Python code + 25% GSM8K math (all 256-seq x 256-tok = 65,536 tok)."""
    c4_seqs = build_c4_calibration(tokenizer, forbidden, num_seqs=128, seq_len=256)
    mix_dict = build_calibration_corpora(tokenizer, forbidden, num_seqs=128, seq_len=256)
    # Use half code + half mixed (math+prose+code) to ensure strong coverage across all domains.
    code_seqs = mix_dict["code"][:64]
    mixed_seqs = mix_dict["mixed"][:64]
    # Interleave deterministically so fold 0/1 or subsets remain balanced.
    out: List[List[int]] = []
    for i in range(64):
        out.append(c4_seqs[2 * i])
        out.append(c4_seqs[2 * i + 1])
        out.append(code_seqs[i])
        out.append(mixed_seqs[i])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="allenai/OLMoE-1B-7B-0125-Instruct")
    parser.add_argument("--out-dir", default="/content/maple_s24_flexe")
    parser.add_argument("--teacher-cache-dir", default="/content/maple_resid_ghost/teacher_layers")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "s24_flexe_report.json"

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

    eval_suite = load_eval_suite(tokenizer)
    baseline_metrics, teacher_dom_lp = evaluate_full_benchmark(
        model, tokenizer, eval_suite, None, device, ppl_batch_size=2, mcq_batch_size=4
    )
    baseline_metrics["wt2_1024"] = compute_wt2_1024(model, tokenizer, device)
    log_message(
        f"BASELINE 64x1024: WT2_1024={baseline_metrics['wt2_1024']} | WT2_256={baseline_metrics['wt2_ppl']} "
        f"| domPPL={baseline_metrics['avg_dom_ppl']} | MCQ={baseline_metrics['avg_mcq']}%"
    )
    teacher_layer_paths = save_teacher_layers_to_disk(model, Path(args.teacher_cache_dir))

    cal_seqs = _build_balanced_65k_calibration(tokenizer, eval_suite["forbidden_13grams"])
    log_message(f"Built balanced C4+Code+Mixed calibration: {len(cal_seqs)} x {len(cal_seqs[0])} = {len(cal_seqs)*len(cal_seqs[0])} tok")
    cos, sin, causal = _build_position_and_mask(model, len(cal_seqs[0]), device, load_dtype)
    comp_cfg = SequentialCompConfig(alpha_ridge_frac=0.005, alpha_min=0.45, alpha_max=1.85)
    comp_cfg_sp = SequentialCompConfig(alpha_ridge_frac=0.02, alpha_min=0.80, alpha_max=1.30)

    specs: List[Dict[str, Any]] = [
        {"name": "sparsegpt_24_bal", "track": "sparse_24", "sp_method": "sparsegpt_24", "seq": False, "alpha": False},
        {"name": "maple_sgpt_24_seq_a", "track": "sparse_24", "sp_method": "sparsegpt_24", "seq": True, "alpha": True},
        {"name": "maple_sgpt_50u_seq_a", "track": "sparse_50u", "sp_method": "sparsegpt_50", "seq": True, "alpha": True},
        {"name": "maple_32e_bal_seq_a", "track": "dense_32e", "counts": (32,) * 16, "gatels_lam": 0.0, "blend": 0.0},
        {"name": "maple_flex_gentle_bal_a", "track": "dense_flexe", "counts": FLEXE_GENTLE_16, "gatels_lam": 0.0, "blend": 0.0},
        {"name": "maple_flex_steep_bal_a", "track": "dense_flexe", "counts": FLEXE_STEEP_16, "gatels_lam": 0.0, "blend": 0.0},
        {"name": "maple_32e_bal_gatels_r2", "track": "dense_32e", "counts": (32,) * 16, "gatels_lam": 2.0, "blend": 0.7},
        {"name": "maple_flex_gentle_gls", "track": "dense_flexe", "counts": FLEXE_GENTLE_16, "gatels_lam": 2.0, "blend": 0.7},
    ]

    report: Dict[str, Any] = {
        "model_id": args.model_id,
        "cal_tokens": len(cal_seqs) * len(cal_seqs[0]),
        "baseline": baseline_metrics,
        "results": [],
    }

    for spec in specs:
        t0 = time.time()
        restore_model_from_disk(model, teacher_layer_paths, num_experts, device, load_dtype)

        cur_t = [model.model.embed_tokens(torch.tensor([s], dtype=torch.long, device=device))[0].detach().cpu() for s in cal_seqs]
        sequential = bool(spec.get("seq", True))
        cur_s = list(cur_t) if sequential else []
        zero_pct = 0.0
        gls_applied = 0

        for li in range(num_layers):
            layer = model.model.layers[li]
            mi_l, aa_l, tg_l, nxt_t = [], [], [], []
            with torch.no_grad():
                for s_idx, th_cpu in enumerate(cur_t):
                    aa_t, mi_t, ho_t = _olmoe_layer_forward_components(
                        layer, th_cpu.unsqueeze(0).to(device=device, dtype=load_dtype), cos, sin, causal
                    )
                    nxt_t.append(ho_t[0].detach().cpu())
                    if sequential:
                        aa_s, mi_s, _ = _olmoe_layer_forward_components(
                            layer, cur_s[s_idx].unsqueeze(0).to(device=device, dtype=load_dtype), cos, sin, causal
                        )
                        aa_l.append(aa_s[0].detach().cpu())
                        mi_l.append(mi_s[0].detach().cpu())
                        tg_l.append((ho_t[0] - aa_s[0]).to(torch.float16).cpu())
                    else:
                        mi_l.append(mi_t[0].detach().cpu())
                        tg_l.append((ho_t[0] - aa_t[0]).to(torch.float16).cpu())

            if spec["track"].startswith("sparse"):
                t_li = time.time()
                z_pct = apply_sparsity_to_layer(layer, mi_l, num_experts, top_k, spec["sp_method"], device, load_dtype)
                zero_pct += z_pct / num_layers
                if spec.get("alpha", False):
                    _apply_alpha_inplace(layer, mi_l, tg_l, top_k, comp_cfg_sp, device, load_dtype)
                log_message(f"    [{spec['name']}] L{li:02d} done in {time.time()-t_li:.1f}s (zero={z_pct:.2f}%)")
            else:
                target_k = int(spec["counts"][li])
                stats, _ = _profile_layer_on_inputs(layer, mi_l, num_experts, top_k, False, device, load_dtype)
                keep_idx = solve_layer_pruning(stats, target_experts=target_k, method="maple_v2_gram", normalize_passes=False).keep_indices
                idx_t = torch.tensor(keep_idx, dtype=torch.long, device=device)
                layer.mlp.gate.weight = nn.Parameter(layer.mlp.gate.weight.data[idx_t].contiguous())
                layer.mlp.gate.num_experts = target_k
                _slice_keep_experts_inplace(layer, keep_idx, device)
                _apply_alpha_inplace(layer, mi_l, tg_l, top_k, comp_cfg, device, load_dtype)
                if float(spec["gatels_lam"]) > 0.0:
                    gs = apply_gatels_router_refit(layer, mi_l, tg_l, top_k, float(spec["gatels_lam"]), device, load_dtype, float(spec["blend"]))
                    gls_applied += int(gs["applied"])

            if sequential and li + 1 < num_layers:
                nxt_s = []
                with torch.no_grad():
                    for aa_cpu, mi_cpu in zip(aa_l, mi_l):
                        nxt_s.append((aa_cpu.to(device=device, dtype=load_dtype) + layer.mlp(mi_cpu.unsqueeze(0).to(device=device, dtype=load_dtype))[0]).detach().cpu())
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
        wt2_1024 = compute_wt2_1024(model, tokenizer, device)
        entry = {
            "name": spec["name"],
            "track": spec["track"],
            "mlp_or_nnz_pct": round(100.0 - zero_pct, 2) if spec["track"].startswith("sparse") else 50.0,
            "gls_applied": gls_applied,
            "build_sec": build_sec,
            "wt2_1024": wt2_1024,
            **metrics,
        }
        report["results"].append(entry)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        log_message(
            f"  {entry['name']:24s} | {spec['track']:11s} | {entry['mlp_or_nnz_pct']:5.2f}% "
            f"| WT2_1024={wt2_1024:6.2f} | WT2_256={entry['wt2_ppl']:6.2f} | domPPL={entry['avg_dom_ppl']:6.2f} "
            f"| KLD={entry['avg_dom_kld']:.4f} | Top1={entry['avg_dom_top1']:5.2f}% | MCQ={entry['avg_mcq']:5.2f}% "
            f"| gls={gls_applied}/16 | build={build_sec}s | eval={entry['eval_sec']}s"
        )

    log_message(f"S24 + FLEXE + GATELS SHOOTOUT COMPLETE -> {report_path}")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
