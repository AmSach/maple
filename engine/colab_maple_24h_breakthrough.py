"""Real-GPU Breakthrough Shootout: `MAPLE-24H` (STRICT <= 49.22% Total FP16 Bytes Including ALL 2:4 Metadata!).

Every single row reports BOTH:
  - `nnz_pct`: non-zero weight ratio
  - `total_fp16_bytes_pct`: EXACT byte footprint vs unpruned `64E` FP16 including every cuSPARSELt
    `2:4` index bit (`(K_total / 1024) * (9 / 16)`!).

Direct apples-to-apples comparisons against `FN-Prune` (`32E` dense = `50.00%` bytes, `WT2=32.48 / 41.65`,
`MCQ=42.86%`), `REAP` (`50.00%`, `MCQ=44.25%`), and `MAPLE-Seq` (`50.00%`, `WT2=24.23`, `MCQ=51.00%`):
  1. `maple_24h_64e_rw`          : `64E` (`56.25%` bytes) router-weighted (`g^2`) + post-`gu` refresh + seq + `alpha_e`
  2. `maple_24h_56e_unif_rw`     : **`56E` (`49.22%` bytes <= 50%!)** `MAPLE v2` drop 8 + `MAPLE-24H` + seq + `alpha_e`
  3. `maple_24h_56e_flex_rw`     : **`56E` (`49.22%` bytes <= 50%!)** `dKLD` Flex (`64..48`) + `MAPLE-24H` + seq + `alpha_e`
  4. `maple_24h_56e_flex_unw`    : Ablation: same `56E` Flex (`49.22%`) with **unweighted** `SparseGPT 2:4` (no `g^2`!)
  5. `maple_24h_48e_flex_rw`     : **EXACT `48E` (`42.19%` bytes!!)** even smaller than `32E` dense (`50%`)!
  6. `maple_24h_56e_flex_rw_g05` : `56E` Flex (`49.22%`) with gentler `g^1` (`p=1.0`) weighting ablation
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from colab_maple_fn_novice_shootout import _apply_alpha_inplace, _slice_keep_experts_inplace, compute_wt2_1024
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
from maple_seq_compensate import SequentialCompConfig
from maple_sparse24_router import apply_maple_24h_to_layer, compute_sparse24_total_fp16_byte_ratio
from maple_v2_solver import solve_layer_pruning

# Sum = 896 / 1024 experts (mean 56.0 -> 56/64 * 9/16 = 49.22% TRUE FP16 bytes incl. ALL 2:4 metadata!).
FLEXE_56_16: Tuple[int, ...] = (64, 64, 64, 64, 62, 60, 58, 56, 54, 52, 50, 48, 48, 48, 48, 56)
# Sum = 768 / 1024 experts (mean 48.0 -> 48/64 * 9/16 = 42.19% TRUE FP16 bytes — 15.6% SMALLER than 32E dense!).
FLEXE_48_16: Tuple[int, ...] = (56, 58, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 40, 40, 40, 44)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="allenai/OLMoE-1B-7B-0125-Instruct")
    parser.add_argument("--out-dir", default="/content/maple_24h")
    parser.add_argument("--teacher-cache-dir", default="/content/maple_resid_ghost/teacher_layers")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "maple_24h_report.json"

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
    assert sum(FLEXE_56_16) == 896
    assert sum(FLEXE_48_16) == 768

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
    comp_cfg = SequentialCompConfig(alpha_ridge_frac=0.015, alpha_min=0.55, alpha_max=1.35)

    specs: List[Dict[str, Any]] = [
        {"name": "maple_24h_56e_flex_rw", "counts": FLEXE_56_16, "rw_pow": 2.0, "recomp": True},
        {"name": "maple_24h_56e_flex_unw", "counts": FLEXE_56_16, "rw_pow": 0.0, "recomp": False},
        {"name": "maple_24h_56e_unif_rw", "counts": (56,) * 16, "rw_pow": 2.0, "recomp": True},
        {"name": "maple_24h_56e_flex_g1", "counts": FLEXE_56_16, "rw_pow": 1.0, "recomp": True},
        {"name": "maple_24h_64e_rw", "counts": (64,) * 16, "rw_pow": 2.0, "recomp": True},
        {"name": "maple_24h_48e_flex_rw", "counts": FLEXE_48_16, "rw_pow": 2.0, "recomp": True},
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
        cur_s = list(cur_t)
        zero_pct_avg = 0.0
        kept_total = int(sum(spec["counts"]))

        for li in range(num_layers):
            layer = model.model.layers[li]
            target_k = int(spec["counts"][li])
            mi_l, aa_l, tg_l, nxt_t = [], [], [], []
            with torch.no_grad():
                for s_idx, th_cpu in enumerate(cur_t):
                    _, _, ho_t = _olmoe_layer_forward_components(
                        layer, th_cpu.unsqueeze(0).to(device=device, dtype=load_dtype), cos, sin, causal
                    )
                    nxt_t.append(ho_t[0].detach().cpu())
                    aa_s, mi_s, _ = _olmoe_layer_forward_components(
                        layer, cur_s[s_idx].unsqueeze(0).to(device=device, dtype=load_dtype), cos, sin, causal
                    )
                    aa_l.append(aa_s[0].detach().cpu())
                    mi_l.append(mi_s[0].detach().cpu())
                    tg_l.append((ho_t[0] - aa_s[0]).to(torch.float16).cpu())

            # Step 1: Mild MAPLE v2 Gram expert pruning if target_k < num_experts.
            if target_k < num_experts:
                stats, _ = _profile_layer_on_inputs(layer, mi_l, num_experts, top_k, False, device, load_dtype)
                keep_idx = solve_layer_pruning(stats, target_experts=target_k, method="maple_v2_gram", normalize_passes=False).keep_indices
                idx_t = torch.tensor(keep_idx, dtype=torch.long, device=device)
                layer.mlp.gate.weight = nn.Parameter(layer.mlp.gate.weight.data[idx_t].contiguous())
                layer.mlp.gate.num_experts = target_k
                _slice_keep_experts_inplace(layer, keep_idx, device)

            # Step 2: Router-weighted SparseGPT 2:4 + optional post-gate_up Hessian refresh!
            z_pct = apply_maple_24h_to_layer(
                layer, mi_l, num_experts=target_k, top_k=top_k, device=device, dtype=load_dtype,
                router_weight_power=float(spec["rw_pow"]), recompute_down_hessian=bool(spec["recomp"]),
                use_sparsegpt=True, damp_frac=0.01, n_m_pattern=(2, 4),
            )
            zero_pct_avg += z_pct / num_layers

            # Step 3: Closed-form per-expert alpha_e cancels BOTH routing inflation & 2:4 shrink!
            _apply_alpha_inplace(layer, mi_l, tg_l, top_k, comp_cfg, device, load_dtype)

            if li + 1 < num_layers:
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
        byte_pct = round(100.0 * compute_sparse24_total_fp16_byte_ratio(kept_total, num_layers * num_experts), 2)
        nnz_pct = round(100.0 * (kept_total / (num_layers * num_experts)) * (1.0 - zero_pct_avg / 100.0), 2)
        entry = {
            "name": spec["name"],
            "kept_experts_total": kept_total,
            "nnz_pct_of_orig": nnz_pct,
            "total_fp16_bytes_pct": byte_pct,
            "build_sec": build_sec,
            "wt2_1024": wt2_1024,
            **metrics,
        }
        report["results"].append(entry)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        log_message(
            f"  {entry['name']:24s} | E={kept_total:4d} | NNZ={nnz_pct:5.2f}% | FP16+idx={byte_pct:5.2f}% "
            f"| WT2_1024={wt2_1024:6.2f} | WT2_256={entry['wt2_ppl']:6.2f} | domPPL={entry['avg_dom_ppl']:6.2f} "
            f"| KLD={entry['avg_dom_kld']:.4f} | Top1={entry['avg_dom_top1']:5.2f}% | MCQ={entry['avg_mcq']:5.2f}% "
            f"| build={build_sec}s | eval={entry['eval_sec']}s"
        )

    log_message(f"MAPLE-24H SHOOTOUT COMPLETE -> {report_path}")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
