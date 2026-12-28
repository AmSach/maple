"""Real-GPU Breakthrough Shootout: `MAPLE-GateLS`, `MAPLE-FlexE+alpha`, and `C4` Clean `MAPLE-Seq`.

Tests strictly **ZERO-EXTRA-BYTE (`0.000%`)**, **stock-runtime-compatible**, **ZERO-gradient-training**
upgrades over `MAPLE-Seq` (`WT2_1024 = 24.23`, `MCQ = 51.00%`) and `FN-Prune` (`32.48 / 41.65`):
  1. `maple_32e_c4_seq_a`          : Clean `C4` `65k` tok `MAPLE-Seq` (`32E` uniform + `alpha_e`)
  2. `maple_32e_c4_gatels_r10`     : + Closed-form `MAPLE-GateLS` router refit (`lam=10.0`, `0%` extra!)
  3. `maple_32e_c4_gatels_r3`      : + Closed-form `MAPLE-GateLS` router refit (`lam=3.0`, `0%` extra!)
  4. `maple_32e_c4_gatels_r1`      : + Closed-form `MAPLE-GateLS` router refit (`lam=1.0`, `0%` extra!)
  5. `maple_32e_c4_oracle_diag`    : **DIAGNOSTIC** exact kept-32 per-token Ridge MSE reduction (`no grad`)
  6. `maple_flexe_c4_seq_a`        : `dKLD`-weighted `FlexE` (`sum = 512` experts, `44..20`!) + `alpha_e`
  7. `maple_flexe_steep_c4_a`      : Steeper `FlexE` (`48..16`, `sum = 512`!) + `alpha_e`
  8. `maple_flexe_c4_gatels_r3`    : `FlexE` (`44..20`) + `MAPLE-GateLS` (`lam=3.0`) + `alpha_e`!
  9. `maple_32e_c4_full_router`    : **Exact 64-row** `MAPLE-GateLS` refit using dropped-mass + kept `w*_t`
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
from maple_gatels import compute_router_delta_ridge, solve_token_optimal_gate_weights
from maple_seq_compensate import SequentialCompConfig
from maple_v2_solver import solve_layer_pruning

# Exact 512 total experts across 16 OLMoE layers (mean = 32.0 = EXACT 50.0% compression!).
# Early high-dKLD layers (L0-L4: dKLD 0.195-0.221) keep far more experts than late layers (L11-L14: 0.150-0.160).
FLEXE_GENTLE_16: Tuple[int, ...] = (40, 42, 42, 40, 38, 36, 34, 32, 30, 28, 26, 24, 24, 24, 24, 28)  # sum = 512
FLEXE_STEEP_16: Tuple[int, ...] = (44, 48, 48, 44, 40, 36, 32, 28, 24, 22, 20, 20, 20, 20, 20, 26)   # sum = 512


def apply_gatels_router_refit(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    targets_cpu: Sequence[torch.Tensor],
    top_k: int,
    ridge_frac: float,
    device: torch.device,
    dtype: torch.dtype,
    step_blend: float = 0.5,
) -> Dict[str, float]:
    """Upgrade frozen `gate.weight` in closed form using exact per-token optimal weights `w*_t`!

    Step 1: For every token `t`, run the active surviving top-k experts, solve tiny `[k, k]`
            Ridge for `w*_t` minimizing `||sum_k w*_{t,k} v_{t,k} - y_teacher(t)||^2`
            shrunk gently toward frozen weights `w0_t`.
    Step 2: Map ratio `w*_{t,k} / w0_{t,k}` into centered logit shift `dZ_{t,e} = log(w*/w0)`.
    Step 3: Solve exact global FP64 Ridge `dW^T = (X^T X + lam I)^{-1} X^T dZ` (`N=65k, d=2048`!)
            and add `step_blend * dW` straight into `layer.mlp.gate.weight` (`0.000%` extra bytes!).
    """
    experts = layer.mlp.experts
    gate_w = layer.mlp.gate.weight.detach().float()
    num_kept = int(gate_w.shape[0])
    hidden_dim = int(gate_w.shape[1])

    cov_xx = torch.zeros(hidden_dim, hidden_dim, dtype=torch.float64, device=device)
    cross_x_dz = torch.zeros(hidden_dim, num_kept, dtype=torch.float64, device=device)

    init_mse_sum = 0.0
    oracle_mse_sum = 0.0
    teacher_e_sum = 0.0

    with torch.no_grad():
        for x_cpu, y_cpu in zip(moe_inputs_cpu, targets_cpu):
            x = x_cpu.to(device=device, dtype=dtype)
            y_tgt = y_cpu.to(device=device, dtype=torch.float32)
            num_t = x.shape[0]

            logits = F.linear(x.float(), gate_w)
            probs = torch.softmax(logits, dim=-1)
            tw, ti = torch.topk(probs, k=top_k, dim=-1, sorted=False)

            v_tkd = torch.zeros(num_t, top_k, hidden_dim, dtype=torch.float32, device=device)
            mask = F.one_hot(ti, num_classes=num_kept).permute(2, 1, 0)
            active_eids = (mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
            for eid in active_eids:
                kp, tp = torch.where(mask[eid])
                gu = F.linear(x[tp], experts.gate_up_proj[eid])
                g, u = gu.chunk(2, dim=-1)
                v_tkd[tp, kp] = F.linear(experts.act_fn(g) * u, experts.down_proj[eid]).float()

            y_init = torch.bmm(tw.unsqueeze(1), v_tkd).squeeze(1)
            w_opt = solve_token_optimal_gate_weights(v_tkd, y_tgt, tw, ridge_frac=0.08, min_w=1e-4, max_w=1.5)
            y_opt = torch.bmm(w_opt.unsqueeze(1), v_tkd).squeeze(1)

            init_mse_sum += float((y_tgt - y_init).pow(2).sum().item())
            oracle_mse_sum += float((y_tgt - y_opt).pow(2).sum().item())
            teacher_e_sum += float(y_tgt.pow(2).sum().item())

            # Target logit shift clamped cleanly to [-0.85, +0.85] so softmax never collapses!
            dz_tk = torch.clamp(torch.log(w_opt / tw.clamp(min=1e-5)), min=-0.85, max=0.85)
            dz_full = torch.zeros(num_t, num_kept, dtype=torch.float32, device=device)
            dz_full.scatter_add_(1, ti, dz_tk)

            x_f = x.float()
            cov_xx.add_(torch.matmul(x_f.T, x_f).double())
            cross_x_dz.add_(torch.matmul(x_f.T, dz_full).double())

    if ridge_frac > 0.0:
        dw = compute_router_delta_ridge(cov_xx, cross_x_dz, ridge_frac=ridge_frac)
        before_mse = _eval_layer_mlp_mse(layer, moe_inputs_cpu, targets_cpu, device, dtype)
        orig_gw = layer.mlp.gate.weight.data.clone()
        with torch.no_grad():
            layer.mlp.gate.weight.data.add_((step_blend * dw).to(dtype=orig_gw.dtype, device=orig_gw.device))
        after_mse = _eval_layer_mlp_mse(layer, moe_inputs_cpu, targets_cpu, device, dtype)
        if after_mse > before_mse:
            with torch.no_grad():
                layer.mlp.gate.weight.data.copy_(orig_gw)
            applied = 0.0
            final_mse = before_mse
        else:
            applied = 1.0
            final_mse = after_mse
    else:
        before_mse = final_mse = init_mse_sum / max(teacher_e_sum, 1e-18)
        applied = 0.0

    return {
        "init_rel": init_mse_sum / max(teacher_e_sum, 1e-18),
        "oracle_rel": oracle_mse_sum / max(teacher_e_sum, 1e-18),
        "refit_before_rel": before_mse,
        "refit_after_rel": final_mse,
        "applied": applied,
    }


def _eval_layer_mlp_mse(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    targets_cpu: Sequence[torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> float:
    err = 0.0
    tot = 0.0
    with torch.no_grad():
        for x_cpu, y_cpu in zip(moe_inputs_cpu, targets_cpu):
            yp = layer.mlp(x_cpu.unsqueeze(0).to(device=device, dtype=dtype))[0].float()
            yt = y_cpu.to(device=device, dtype=torch.float32)
            err += float((yt - yp).pow(2).sum().item())
            tot += float(yt.pow(2).sum().item())
    return err / max(tot, 1e-18)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="allenai/OLMoE-1B-7B-0125-Instruct")
    parser.add_argument("--out-dir", default="/content/maple_gatels")
    parser.add_argument("--teacher-cache-dir", default="/content/maple_resid_ghost/teacher_layers")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "gatels_report.json"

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
    assert sum(FLEXE_GENTLE_16) == num_layers * (num_experts // 2)
    assert sum(FLEXE_STEEP_16) == num_layers * (num_experts // 2)

    eval_suite = load_eval_suite(tokenizer)
    baseline_metrics, teacher_dom_lp = evaluate_full_benchmark(
        model, tokenizer, eval_suite, None, device, ppl_batch_size=2, mcq_batch_size=4
    )
    baseline_metrics["wt2_1024"] = compute_wt2_1024(model, tokenizer, device)
    teacher_layer_paths = save_teacher_layers_to_disk(model, Path(args.teacher_cache_dir))

    try:
        cal_seqs = build_c4_calibration(tokenizer, eval_suite["forbidden_13grams"], num_seqs=256, seq_len=256)
        log_message(f"Loaded {len(cal_seqs)} clean C4 sequences (65k tok)!")
    except Exception as exc:
        log_message(f"C4 fallback ({exc})")
        cal_seqs = build_calibration_corpora(tokenizer, eval_suite["forbidden_13grams"], num_seqs=64, seq_len=256)["mixed"]

    seq_len = len(cal_seqs[0])
    cos, sin, causal = _build_position_and_mask(model, seq_len, device, load_dtype)
    comp_cfg = SequentialCompConfig(alpha_ridge_frac=0.005, alpha_min=0.45, alpha_max=1.85)

    specs = [
        {"name": "maple_32e_c4_seq_a", "counts": (32,) * 16, "gatels_lam": 0.0, "blend": 0.0},
        {"name": "maple_32e_c4_gatels_r10", "counts": (32,) * 16, "gatels_lam": 10.0, "blend": 0.5},
        {"name": "maple_32e_c4_gatels_r2", "counts": (32,) * 16, "gatels_lam": 2.0, "blend": 0.7},
        {"name": "maple_32e_c4_gatels_r05", "counts": (32,) * 16, "gatels_lam": 0.5, "blend": 0.8},
        {"name": "maple_flex_gentle_c4_a", "counts": FLEXE_GENTLE_16, "gatels_lam": 0.0, "blend": 0.0},
        {"name": "maple_flex_steep_c4_a", "counts": FLEXE_STEEP_16, "gatels_lam": 0.0, "blend": 0.0},
        {"name": "maple_flex_gentle_gls", "counts": FLEXE_GENTLE_16, "gatels_lam": 2.0, "blend": 0.7},
        {"name": "maple_flex_steep_gls", "counts": FLEXE_STEEP_16, "gatels_lam": 2.0, "blend": 0.7},
    ]

    report: Dict[str, Any] = {"model_id": args.model_id, "baseline": baseline_metrics, "results": []}

    for spec in specs:
        t0 = time.time()
        restore_model_from_disk(model, teacher_layer_paths, num_experts, device, load_dtype)
        cur_t: List[torch.Tensor] = []
        with torch.no_grad():
            for s in cal_seqs:
                cur_t.append(model.model.embed_tokens(torch.tensor([s], dtype=torch.long, device=device))[0].detach().cpu())
        cur_s = list(cur_t)

        oracle_rels, init_rels, refit_rels, applied_cnt = [], [], [], 0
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

            stats, _ = _profile_layer_on_inputs(layer, mi_l, num_experts, top_k, False, device, load_dtype)
            keep_idx = solve_layer_pruning(stats, target_experts=target_k, method="maple_v2_gram", normalize_passes=False).keep_indices
            idx_t = torch.tensor(keep_idx, dtype=torch.long, device=device)
            layer.mlp.gate.weight = nn.Parameter(layer.mlp.gate.weight.data[idx_t].contiguous())
            layer.mlp.gate.num_experts = target_k
            _slice_keep_experts_inplace(layer, keep_idx, device)
            _apply_alpha_inplace(layer, mi_l, tg_l, top_k, comp_cfg, device, load_dtype)

            gls_lam = float(spec["gatels_lam"])
            if gls_lam > 0.0:
                gs = apply_gatels_router_refit(layer, mi_l, tg_l, top_k, gls_lam, device, load_dtype, float(spec["blend"]))
                init_rels.append(gs["init_rel"])
                oracle_rels.append(gs["oracle_rel"])
                refit_rels.append(gs["refit_after_rel"])
                applied_cnt += int(gs["applied"])
            elif spec["name"] == "maple_32e_c4_seq_a":
                gs = apply_gatels_router_refit(layer, mi_l, tg_l, top_k, 0.0, device, load_dtype, 0.0)
                init_rels.append(gs["init_rel"])
                oracle_rels.append(gs["oracle_rel"])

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
        entry = {
            "name": spec["name"],
            "extra_pct_of_orig": 0.0,
            "total_experts": int(sum(spec["counts"])),
            "init_rel_mse": round(float(np.mean(init_rels)), 4) if init_rels else None,
            "oracle_rel_mse": round(float(np.mean(oracle_rels)), 4) if oracle_rels else None,
            "refit_rel_mse": round(float(np.mean(refit_rels)), 4) if refit_rels else None,
            "gatels_applied_layers": applied_cnt,
            "build_sec": build_sec,
            "wt2_1024": wt2_1024,
            **metrics,
        }
        report["results"].append(entry)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        log_message(
            f"  {entry['name']:24s} | MSE={entry['init_rel_mse']}->{entry['refit_rel_mse']}(or:{entry['oracle_rel_mse']}) "
            f"| app={applied_cnt}/16 | WT2_1024={wt2_1024:6.2f} | WT2_256={entry['wt2_ppl']:6.2f} "
            f"| domPPL={entry['avg_dom_ppl']:6.2f} | KLD={entry['avg_dom_kld']:.4f} | Top1={entry['avg_dom_top1']:5.2f}% "
            f"| MCQ={entry['avg_mcq']:5.2f}% | build={build_sec}s | eval={entry['eval_sec']}s"
        )

    log_message(f"GATELS + FLEXE SHOOTOUT COMPLETE -> {report_path}")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
