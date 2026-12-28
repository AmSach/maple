"""Follow-up Real-GPU Scientific Proof on OLMoE-1B-7B (`T4` / `A100`).

Directly answers the 4 hardest reviewer questions after `shootout_v3`:
  1. **Fairness after recovery**: Does `MAPLE v2` STILL beat `REAP` and `awslabs/HOPE`
     after identical `60`-step `OffPolicy-FKL` (`router+norm`, `1.18M`, `lr=3e-4`)?
  2. **True nonlinear layer-sensitivity DP (`maple_v4_empirical_dp`)**: Why did local
     relative-error DP lose to uniform `MAPLE v2` (`30.05` / `73.78` vs `21.45`)?
     Measure exact per-layer downstream `dKLD_l` in `no_grad()`, solve DP weighted by
     `dKLD_l` (guarded `[24, 40]` and wider `[20, 44]`), and check end-to-end PPL/KLD!
  3. **Full attention + router + norm (`trunk`) recovery**: How close to unpruned
     `PPL 8.19` does `50%`-pruned `OLMoE-1B-7B` get in 80 steps of `OffPolicy-FKL`?
     Plus `20` steps of `ShortOPD` polish on top (`MAPLE v2 -> FKL -> ShortOPD`),
     measuring real `160`-token autoregressive repetition loop rate!
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from colab_maple_v4_shortopd_shootout import (
    MaskingRouterWrapper,
    _evaluate_model,
    build_decontaminated_corpus,
    detect_model_moe_config,
    find_moe_layers,
    log_message,
    physically_slice_model_for_recovery,
    restore_full_and_slice,
    run_recovery_round_exact,
    set_layer_masks,
)
from maple_baselines_hope import build_hope_unsigned_f_matrix, solve_hope_slsqp_qp
from maple_short_opd import ShortOPDConfig, detect_repetitive_suffix_cut
from maple_v2_solver import LayerProfileStats, load_layer_stats_npz, solve_layer_pruning
from maple_v3_allocator import optimize_nonuniform_allocation


def compute_loop_rate(
    model: nn.Module,
    val_seqs: List[List[int]],
    device: torch.device,
    eos_token_id: int | None,
    num_prompts: int = 10,
    max_new_tokens: int = 160,
) -> Dict[str, float]:
    """Measure real autoregressive 4-gram repetition loop rate and wasted loop tokens."""
    model.eval()
    looped = 0
    total_new = 0
    total_saved = 0
    prompts = val_seqs[:num_prompts]
    for seq in prompts:
        prompt_ids = torch.tensor([seq[:96]], dtype=torch.long, device=device)
        prompt_mask = torch.ones_like(prompt_ids)
        with torch.no_grad():
            gen = model.generate(
                prompt_ids,
                attention_mask=prompt_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=eos_token_id if eos_token_id is not None else int(seq[-1]),
                eos_token_id=eos_token_id,
            )
        new_toks = gen[0, 96:].tolist()
        if not new_toks:
            continue
        cut = detect_repetitive_suffix_cut(new_toks, min_ngram=4, max_cycles=3)
        total_new += len(new_toks)
        if cut < len(new_toks):
            looped += 1
            total_saved += len(new_toks) - cut
    return {
        "num_prompts": len(prompts),
        "loop_rate_pct": round(100.0 * looped / max(1, len(prompts)), 1),
        "wasted_loop_tokens_pct": round(100.0 * total_saved / max(1, total_new), 2),
        "total_generated_tokens": total_new,
    }


def optimize_empirical_sensitivity_dp(
    stats_list: List[LayerProfileStats],
    layer_d_kld: List[float],
    avg_target_k: int,
    k_min: int,
    k_max: int,
    step: int = 4,
) -> Dict[int, List[int]]:
    """Exact DP minimizing sum_l (layer_d_kld[l] * rel_err_l(k_l) / ref_err_l) under sum_l k_l <= budget."""
    num_layers = len(stats_list)
    total_budget = num_layers * avg_target_k
    ks = list(range(k_min, k_max + 1, step))
    if avg_target_k not in ks:
        ks = sorted(set(ks + [avg_target_k]))

    # Precompute exact local error curve per layer and normalize at avg_target_k.
    curves: List[Dict[int, Tuple[float, List[int]]]] = []
    for li, st in enumerate(stats_list):
        raw_map: Dict[int, Tuple[float, List[int]]] = {}
        for k_val in ks:
            sol = solve_layer_pruning(st, target_experts=k_val, method="maple_v2_gram", normalize_passes=False)
            raw_map[k_val] = (max(sol.relative_error_raw, 1e-8), sol.keep_indices)
        ref_err = raw_map[avg_target_k][0]
        weight = max(layer_d_kld[li], 1e-5)
        curves.append({k_val: (weight * (err / ref_err), keep) for k_val, (err, keep) in raw_map.items()})

    # Exact integer knapsack DP.
    inf = 1e30
    dp: List[Dict[int, float]] = [{} for _ in range(num_layers + 1)]
    parent: List[Dict[int, Tuple[int, int]]] = [{} for _ in range(num_layers + 1)]
    dp[0][0] = 0.0
    for li in range(num_layers):
        for used_k, cur_cost in dp[li].items():
            for k_val, (cost_l, _keep) in curves[li].items():
                nxt = used_k + k_val
                if nxt > total_budget:
                    continue
                cand = cur_cost + cost_l
                if cand < dp[li + 1].get(nxt, inf):
                    dp[li + 1][nxt] = cand
                    parent[li + 1][nxt] = (used_k, k_val)

    best_used = max(dp[num_layers].keys())
    keep_map: Dict[int, List[int]] = {}
    cursor = best_used
    for li in range(num_layers, 0, -1):
        prev_k, chosen_k = parent[li][cursor]
        keep_map[stats_list[li - 1].layer_idx] = curves[li - 1][chosen_k][1]
        cursor = prev_k
    return keep_map


def main() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = "allenai/OLMoE-1B-7B-0125-Instruct"
    stats_path = "/content/maple_shootout_v3/exact_stats.npz"
    out_path = Path("/content/maple_shootout_v4_followup/followup_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    log_message(f"Loading {model_id} in FP16 on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else None
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, trust_remote_code=True).to(device)
    model.eval()

    cal_seqs, val_seqs = build_decontaminated_corpus(tokenizer, num_cal_seqs=64, num_val_seqs=20, seq_len=256)
    cfg = detect_model_moe_config(model)
    num_experts, top_k, norm_topk, topk_before = (
        cfg["num_experts"], cfg["top_k"], cfg["norm_topk_prob"], cfg["topk_before_softmax"]
    )
    target_k = num_experts // 2
    moe_handles = find_moe_layers(model, topk_before_softmax=topk_before)
    stats_list = load_layer_stats_npz(stats_path)

    # Wrap routers for exact no_grad ablations.
    for h in moe_handles:
        orig_gate = getattr(h.moe_block, h.gate_attr)
        setattr(h.moe_block, h.gate_attr, MaskingRouterWrapper(orig_gate, top_k, norm_topk, topk_before, True))

    base_res = _evaluate_model(model, val_seqs, None, device)
    val_teacher_lp = base_res["teacher_lp"]
    log_message(f"BASELINE 64E: {base_res['metrics']}")
    base_loop = compute_loop_rate(model, val_seqs, device, eos_id)
    log_message(f"BASELINE 64E LOOP: {base_loop}")

    # Step 1: Collect exact HOPE F-matrix on 64 cal seqs (fast ~15s) or reuse cached? Quick 1-pass collect.
    hope_acc = {h.layer_idx: torch.zeros(num_experts, num_experts, dtype=torch.float64, device=device) for h in moe_handles}
    coselect_acc = {h.layer_idx: torch.zeros(num_experts, num_experts, dtype=torch.float64, device=device) for h in moe_handles}
    hooks = []
    def _make_hope_hook(handle):
        li = handle.layer_idx
        def _hk(_mod, args, _out):
            with torch.no_grad():
                x = args[0].reshape(-1, args[0].shape[-1])
                gate_w = getattr(handle.moe_block, handle.gate_attr).base_gate.weight.float()
                logits = torch.nn.functional.linear(x.float(), gate_w)
                probs = torch.softmax(logits, dim=-1)
                tw, ti = torch.topk(probs, k=top_k, dim=-1, sorted=False)
                cur_t = x.shape[0]
                norms = torch.zeros(cur_t, top_k, dtype=torch.float32, device=device)
                mask = torch.nn.functional.one_hot(ti, num_classes=num_experts).permute(2, 1, 0)
                ex = handle.moe_block.experts
                for eid in (mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist():
                    kp, tp = torch.where(mask[eid])
                    gu = torch.nn.functional.linear(x[tp], ex.gate_up_proj[eid])
                    g, u = gu.chunk(2, dim=-1)
                    out = torch.nn.functional.linear(ex.act_fn(g) * u, ex.down_proj[eid]).float()
                    norms[tp, kp] = out.norm(dim=-1)
                gn = (tw * norms).double()
                ri = ti.unsqueeze(2).expand(cur_t, top_k, top_k).reshape(-1)
                ci = ti.unsqueeze(1).expand(cur_t, top_k, top_k).reshape(-1)
                fp = ri * num_experts + ci
                prod = (gn.unsqueeze(2) * gn.unsqueeze(1)).reshape(-1)
                hope_acc[li].view(-1).scatter_add_(0, fp, prod)
                coselect_acc[li].view(-1).scatter_add_(0, fp, torch.ones_like(prod))
        return _hk
    for h in moe_handles:
        hooks.append(h.moe_block.register_forward_hook(_make_hope_hook(h)))
    with torch.no_grad():
        for seq in cal_seqs:
            model(input_ids=torch.tensor([seq], dtype=torch.long, device=device))
    for hk in hooks:
        hk.remove()

    maps: Dict[str, Dict[int, List[int]]] = {
        "reap_mean": {
            st.layer_idx: solve_layer_pruning(st, target_experts=target_k, method="reap_mean", normalize_passes=False).keep_indices
            for st in stats_list
        },
        "maple_v2_gram": {
            st.layer_idx: solve_layer_pruning(st, target_experts=target_k, method="maple_v2_gram", normalize_passes=False).keep_indices
            for st in stats_list
        },
        "hope_unsigned_slsqp": {
            h.layer_idx: solve_hope_slsqp_qp(
                build_hope_unsigned_f_matrix(hope_acc[h.layer_idx].cpu().numpy(), coselect_acc[h.layer_idx].cpu().numpy()),
                num_prune=num_experts - target_k, maxiter=200
            )[0] for h in moe_handles
        },
    }
    del hope_acc, coselect_acc

    # Step 2: Exact empirical per-layer downstream KLD sensitivity (mask one layer at a time to 32E!).
    val_sub = val_seqs[:8]
    val_lp_sub = val_teacher_lp[:8]
    layer_d_kld: List[float] = []
    for h in moe_handles:
        single_mask = {h2.layer_idx: (maps["maple_v2_gram"][h2.layer_idx] if h2.layer_idx == h.layer_idx else list(range(num_experts))) for h2 in moe_handles}
        set_layer_masks(moe_handles, single_mask, num_experts, device)
        dk = _evaluate_model(model, val_sub, val_lp_sub, device)["metrics"]["mean_kld"]
        layer_d_kld.append(dk)
    set_layer_masks(moe_handles, None, num_experts, device)
    log_message(f"EXACT SINGLE-LAYER dKLD (32E): {[round(x, 4) for x in layer_d_kld]}")

    maps["maple_v4_emp_dp_24_40"] = optimize_empirical_sensitivity_dp(stats_list, layer_d_kld, target_k, 24, 40, step=4)
    maps["maple_v4_emp_dp_20_44"] = optimize_empirical_sensitivity_dp(stats_list, layer_d_kld, target_k, 20, 44, step=4)

    report: Dict[str, object] = {
        "baseline": base_res["metrics"],
        "baseline_loop": base_loop,
        "single_layer_dkld_32e": [round(x, 5) for x in layer_d_kld],
        "dp_k_24_40": [len(maps["maple_v4_emp_dp_24_40"][h.layer_idx]) for h in moe_handles],
        "dp_k_20_44": [len(maps["maple_v4_emp_dp_20_44"][h.layer_idx]) for h in moe_handles],
        "one_shot": {},
        "fair_recovery_fkl_router_norm": {},
        "trunk_recovery": {},
        "loops": {"baseline": base_loop},
    }
    log_message(f"EMP_DP_24_40 K: {report['dp_k_24_40']}")
    log_message(f"EMP_DP_20_44 K: {report['dp_k_20_44']}")

    for name, kmap in maps.items():
        set_layer_masks(moe_handles, kmap, num_experts, device)
        ev = _evaluate_model(model, val_seqs, val_teacher_lp, device)["metrics"]
        report["one_shot"][name] = ev
        log_message(f"ONE-SHOT {name:24s} -> KLD={ev['mean_kld']:.4f} | PPL={ev['ppl']:.4f} | Top1={ev['top1_pct']:.2f}%")
        if name in ("reap_mean", "maple_v2_gram"):
            lp = compute_loop_rate(model, val_seqs, device, eos_id)
            report["loops"][f"oneshot_{name}"] = lp
            log_message(f"  LOOP oneshot_{name}: {lp}")

    # Pick winner among MAPLE v2 / emp_dp variants.
    best_maple = min(
        ("maple_v2_gram", "maple_v4_emp_dp_24_40", "maple_v4_emp_dp_20_44"),
        key=lambda k: report["one_shot"][k]["mean_kld"],
    )
    report["best_maple_variant"] = best_maple
    log_message(f"BEST MAPLE INIT: {best_maple}")

    # Unwrap routers and load frozen teacher on CPU RAM (exact zero-approximation swap).
    set_layer_masks(moe_handles, None, num_experts, device)
    for h in moe_handles:
        w = getattr(h.moe_block, h.gate_attr)
        if isinstance(w, MaskingRouterWrapper):
            setattr(h.moe_block, h.gate_attr, w.base_gate)
    teacher = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, trust_remote_code=True).to("cpu")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Step 3: FAIRapples-to-apples 60-step OffPolicy-FKL (router+norm, 1.18M, lr=3e-4).
    for name in ("hope_unsigned_slsqp", "reap_mean", best_maple):
        restore_full_and_slice(model, teacher, moe_handles, maps[name], num_experts, device)
        res = run_recovery_round_exact(
            student=model, teacher_model_cpu_or_gpu=teacher, teacher_on_gpu=False,
            cal_seqs=cal_seqs, val_seqs=val_seqs, val_teacher_lp=val_teacher_lp,
            steps=60, num_rounds=1, on_policy=False, rollout_new_tokens=48,
            learning_rate=3e-4, reverse_kl_mix=0.0, trainable_mode="router+norm",
            eos_token_id=eos_id, device=device, label=f"FAIR-FKL-{name}",
        )
        report["fair_recovery_fkl_router_norm"][name] = res
        report["loops"][f"fkl_{name}"] = compute_loop_rate(model, val_seqs, device, eos_id)
        log_message(f"  LOOP fkl_{name}: {report['loops'][f'fkl_{name}']}")

    # Step 4: Attention + Router + Norm (`trunk`, ~269M params) recovery on BEST MAPLE!
    restore_full_and_slice(model, teacher, moe_handles, maps[best_maple], num_experts, device)
    trunk_fkl = run_recovery_round_exact(
        student=model, teacher_model_cpu_or_gpu=teacher, teacher_on_gpu=False,
        cal_seqs=cal_seqs, val_seqs=val_seqs, val_teacher_lp=val_teacher_lp,
        steps=60, num_rounds=1, on_policy=False, rollout_new_tokens=48,
        learning_rate=2e-5, reverse_kl_mix=0.0, trainable_mode="trunk",
        eos_token_id=eos_id, device=device, label=f"TRUNK-FKL-{best_maple}",
    )
    report["trunk_recovery"]["fkl_60steps"] = trunk_fkl
    report["loops"][f"trunk_fkl_{best_maple}"] = compute_loop_rate(model, val_seqs, device, eos_id)
    log_message(f"  LOOP trunk_fkl_{best_maple}: {report['loops'][f'trunk_fkl_{best_maple}']}")

    # Step 5: Polish with 20 steps of ShortOPD (real on-policy Reverse+Forward KL) on top of trunk-FKL!
    trunk_opd = run_recovery_round_exact(
        student=model, teacher_model_cpu_or_gpu=teacher, teacher_on_gpu=False,
        cal_seqs=cal_seqs, val_seqs=val_seqs, val_teacher_lp=val_teacher_lp,
        steps=20, num_rounds=1, on_policy=True, rollout_new_tokens=64,
        learning_rate=1e-5, reverse_kl_mix=0.5, trainable_mode="trunk",
        eos_token_id=eos_id, device=device, label=f"TRUNK-FKL+ShortOPD-{best_maple}",
    )
    report["trunk_recovery"]["fkl_then_shortopd_20"] = trunk_opd
    report["loops"][f"trunk_fkl_shortopd_{best_maple}"] = compute_loop_rate(model, val_seqs, device, eos_id)
    log_message(f"  LOOP trunk_fkl_shortopd_{best_maple}: {report['loops'][f'trunk_fkl_shortopd_{best_maple}']}")

    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log_message(f"FOLLOWUP COMPLETE -> {out_path}")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
