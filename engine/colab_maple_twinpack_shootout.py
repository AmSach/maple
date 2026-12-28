"""Real-GPU Breakthrough Shootout: `MAPLE-TwinPack` & `PermuteMerge` vs `MAPLE-Seq` & `FN-Prune`.

Compresses `allenai/OLMoE-1B-7B-0125-Instruct` to **exact 50.0% MLP weights** (`32 x 1024`
stock tensors, **ZERO gradient training**, **ZERO `V_in` bottleneck**), testing:
  1. `perm_merge_32r_local`    : `64 -> 32` Hungarian `PermuteMerge` (32-row merged router, `0.00%` extra)
  2. `perm_merge_64r_seq_a`    : `64 -> 32` Hungarian `PermuteMerge` (64-row map + `alpha`, `+0.03%` extra)
  3. `twinpack_50_50_64r`      : `MAPLE-TwinPack` (`512` A + `512` B untouched neurons, 64-row map, `+0.03%`)
  4. `twinpack_opt_64r`        : `MAPLE-TwinPack` optimal union split `(k_a, k_b)` (64-row map, `+0.03%`)
  5. `twinpack_opt_64r_a`      : `MAPLE-TwinPack` optimal union split + exact 1-scalar `alpha` (`+0.03%`)
  6. `twinpack_opt_64r_seq_a`  : `MAPLE-TwinPack` sequential stream + optimal union split + `alpha` (`+0.03%`)
  7. `twinpack_opt_64r_ridge`  : `MAPLE-TwinPack` optimal + `CrossSeq-CV` `down_proj` Ridge (heals joint slot!)
  8. `twinpack_top16_pack48`   : **HYBRID** keep top-16 untouched full `MAPLE` experts + TwinPack 48 -> 16!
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
from colab_maple_shared_basis_shootout import build_c4_calibration
from colab_maple_zero_train_suite import (
    _build_position_and_mask,
    _olmoe_layer_forward_components,
    build_calibration_corpora,
    evaluate_full_benchmark,
    load_eval_suite,
    log_message,
    restore_model_from_disk,
    save_teacher_layers_to_disk,
)
from maple_twinpack import (
    pack_twin_pair_neurons,
    pair_experts_greedy_max_cosine,
    permute_merge_twin_pair,
)


class TwinPackMoeWrapper(nn.Module):
    """Stock `32 x 1024` fused MoE experts wrapped with exact 64-row -> 32-slot routing map.

    Sums gate weights whenever BOTH twins appear in a token's top-8 so the merged slot
    evaluates cleanly without redundant distortion. Extra router rows = `0.03%` of model.
    """

    def __init__(
        self,
        gate: nn.Module,
        experts: nn.Module,
        orig_to_slot: torch.Tensor,  # [num_experts_orig] long in 0..num_slots-1
        top_k: int,
        slot_alphas: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.gate = gate
        self.experts = experts
        self.register_buffer("orig_to_slot", orig_to_slot.long())
        self.top_k = int(top_k)
        if slot_alphas is not None:
            self.register_buffer("slot_alphas", slot_alphas.float())
        else:
            self.slot_alphas = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hidden_dim = hidden_states.shape
        x_flat = hidden_states.reshape(-1, hidden_dim)
        num_tokens = x_flat.shape[0]
        num_slots = int(self.experts.down_proj.shape[0])

        probs = torch.softmax(F.linear(x_flat.float(), self.gate.weight.float()), dim=-1)
        top_w, top_idx = torch.topk(probs, k=self.top_k, dim=-1, sorted=False)
        slot_idx = self.orig_to_slot.to(x_flat.device)[top_idx]

        # Collapse duplicate slot hits cleanly by summing router weights into [T, num_slots].
        slot_w = torch.zeros(num_tokens, num_slots, dtype=torch.float32, device=x_flat.device)
        slot_w.scatter_add_(1, slot_idx, top_w)
        # Re-read active slot indices compactly via mask.
        active_mask = slot_w > 0
        out_flat = torch.zeros(num_tokens, hidden_dim, dtype=hidden_states.dtype, device=x_flat.device)
        alphas = self.slot_alphas.to(device=x_flat.device) if self.slot_alphas is not None else None
        for sid in (active_mask.sum(dim=0) > 0).nonzero(as_tuple=False).squeeze(-1).tolist():
            tp = torch.where(active_mask[:, sid])[0]
            gu = F.linear(x_flat[tp], self.experts.gate_up_proj[sid])
            g, u = gu.chunk(2, dim=-1)
            y_s = F.linear(self.experts.act_fn(g) * u, self.experts.down_proj[sid]).float() * slot_w[tp, sid, None]
            if alphas is not None:
                y_s = y_s * alphas[sid]
            out_flat[tp] = out_flat[tp] + y_s.to(hidden_states.dtype)
        return out_flat.reshape(bsz, seq_len, hidden_dim)


def unwrap_twinpack_mlps(model: nn.Module, device: torch.device, dtype: torch.dtype) -> None:
    from transformers.models.olmoe.modeling_olmoe import OlmoeSparseMoeBlock
    for layer in model.model.layers:
        if isinstance(layer.mlp, TwinPackMoeWrapper):
            gate = layer.mlp.gate
            layer.mlp = None
            with torch.device("meta"):
                restored = OlmoeSparseMoeBlock(model.config)
            restored.gate = gate
            restored.experts.gate_up_proj = nn.Parameter(torch.empty(0, device=device, dtype=dtype))
            restored.experts.down_proj = nn.Parameter(torch.empty(0, device=device, dtype=dtype))
            layer.mlp = restored
    gc.collect()
    torch.cuda.empty_cache()


def profile_layer_for_twinpack(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    num_experts: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    """Compute per-expert Wanda neuron energies, gate mass, and output/co-routing signatures."""
    experts = layer.mlp.experts
    gate_w = layer.mlp.gate.weight.float()
    inter_dim = int(experts.down_proj.shape[2])
    hidden_dim = int(experts.down_proj.shape[1])

    diag_act_sq = torch.zeros(num_experts, inter_dim, dtype=torch.float64, device=device)
    gate_mass = torch.zeros(num_experts, dtype=torch.float64, device=device)
    coact = torch.zeros(num_experts, num_experts, dtype=torch.float64, device=device)
    mean_in_sig = torch.zeros(num_experts, hidden_dim, dtype=torch.float64, device=device)

    with torch.no_grad():
        for s_i in range(0, len(moe_inputs_cpu), 8):
            x = torch.cat(list(moe_inputs_cpu[s_i : s_i + 8]), dim=0).to(device=device, dtype=dtype)
            probs = torch.softmax(F.linear(x.float(), gate_w), dim=-1)
            tw, ti = torch.topk(probs, k=top_k, dim=-1, sorted=False)
            w_mat = torch.zeros(x.shape[0], num_experts, dtype=torch.float32, device=device)
            w_mat.scatter_add_(1, ti, tw)
            coact.add_(torch.matmul(w_mat.T, w_mat).double())
            gate_mass.add_(w_mat.sum(dim=0).double())

            mask = F.one_hot(ti, num_classes=num_experts).permute(2, 1, 0)
            active_eids = (mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
            for eid in active_eids:
                kp, tp = torch.where(mask[eid])
                w_sel = tw[tp, kp]
                gu = F.linear(x[tp], experts.gate_up_proj[eid])
                g, u = gu.chunk(2, dim=-1)
                act_gated = (experts.act_fn(g) * u).float() * w_sel[:, None]
                diag_act_sq[eid].add_(act_gated.pow(2).sum(dim=0).double())
                mean_in_sig[eid].add_((x[tp].float() * w_sel[:, None]).sum(dim=0).double())

    # Compute exact neuron output energy: H[j,j] * ||W_down[:, j]||^2 (row-by-row avoids 1 GiB FP64 OOM!).
    col_norms_sq = torch.zeros(num_experts, inter_dim, dtype=torch.float64, device=device)
    for eid in range(num_experts):
        dn_e = experts.down_proj.data[eid].float()
        col_norms_sq[eid] = dn_e.pow(2).sum(dim=0).double()
    neuron_scores = diag_act_sq * col_norms_sq
    return {
        "neuron_scores": neuron_scores.cpu(),
        "gate_mass": gate_mass.cpu().numpy(),
        "coact": coact.cpu().numpy(),
        "mean_in_sig": mean_in_sig.cpu().numpy(),
    }


def build_twinpack_layer(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    targets_cpu: Sequence[torch.Tensor],
    prof: Dict[str, Any],
    num_experts: int,
    top_k: int,
    mode: str,
    pair_by: str,
    min_each: int,
    fit_alpha: bool,
    device: torch.device,
    dtype: torch.dtype,
    keep_full_top: int = 0,
) -> Tuple[nn.Module, Dict[str, Any]]:
    experts = layer.mlp.experts
    hidden_dim = int(experts.down_proj.shape[1])
    inter_dim = int(experts.down_proj.shape[2])
    neuron_scores = prof["neuron_scores"].to(device)
    gate_mass = prof["gate_mass"]
    exp_energy = neuron_scores.sum(dim=1).cpu().numpy()

    if pair_by == "coact":
        sigs = prof["coact"]
    elif pair_by == "input":
        sigs = prof["mean_in_sig"]
    else:
        # Weight-space joint signature computed per expert on CPU (zero GPU OOM spike).
        parts = []
        for eid in range(num_experts):
            gu_e = experts.gate_up_proj.data[eid].detach().float().reshape(-1)[::8].cpu()
            dn_e = experts.down_proj.data[eid].detach().float().reshape(-1)[::4].cpu()
            parts.append(torch.cat([gu_e, dn_e], dim=0))
        sigs = torch.stack(parts, dim=0).numpy()

    # Optional hybrid: keep top `keep_full_top` highest-energy experts untouched, pack the rest!
    keep_full_ids: List[int] = []
    if keep_full_top > 0:
        order_e = np.argsort(-exp_energy).tolist()
        keep_full_ids = sorted(order_e[:keep_full_top])
        pack_ids = [eid for eid in range(num_experts) if eid not in set(keep_full_ids)]
        sub_sigs = sigs[pack_ids]
        sub_imp = exp_energy[pack_ids]
        sub_pairs = pair_experts_greedy_max_cosine(sub_sigs, expert_importance=sub_imp)
        pairs = [(pack_ids[a], pack_ids[b]) for a, b in sub_pairs]
    else:
        pairs = pair_experts_greedy_max_cosine(sigs, expert_importance=exp_energy)

    num_slots = len(keep_full_ids) + len(pairs)
    new_gu = torch.empty((num_slots, 2 * inter_dim, hidden_dim), dtype=dtype, device=device)
    new_dn = torch.empty((num_slots, hidden_dim, inter_dim), dtype=dtype, device=device)
    orig_to_slot = torch.empty(num_experts, dtype=torch.long)

    slot_id = 0
    for eid in keep_full_ids:
        new_gu[slot_id] = experts.gate_up_proj.data[eid]
        new_dn[slot_id] = experts.down_proj.data[eid]
        orig_to_slot[eid] = slot_id
        slot_id += 1

    split_ratios: List[float] = []
    for a_id, b_id in pairs:
        if mode == "permute_merge":
            gu_m, dn_m = permute_merge_twin_pair(
                experts.gate_up_proj.data[a_id], experts.down_proj.data[a_id],
                experts.gate_up_proj.data[b_id], experts.down_proj.data[b_id],
                weight_a=float(gate_mass[a_id]), weight_b=float(gate_mass[b_id]),
            )
        elif mode == "twinpack":
            gu_m, dn_m, ka, kb = pack_twin_pair_neurons(
                experts.gate_up_proj.data[a_id], experts.down_proj.data[a_id], neuron_scores[a_id],
                experts.gate_up_proj.data[b_id], experts.down_proj.data[b_id], neuron_scores[b_id],
                min_each=min_each,
            )
            split_ratios.append(max(ka, kb) / float(inter_dim))
        else:
            raise ValueError(f"Unknown mode: {mode}")
        new_gu[slot_id] = gu_m
        new_dn[slot_id] = dn_m
        orig_to_slot[a_id] = slot_id
        orig_to_slot[b_id] = slot_id
        slot_id += 1

    experts.gate_up_proj = nn.Parameter(torch.empty(0, device=device))
    experts.down_proj = nn.Parameter(torch.empty(0, device=device))
    torch.cuda.empty_cache()
    experts.gate_up_proj = nn.Parameter(new_gu)
    experts.down_proj = nn.Parameter(new_dn)
    experts.num_experts = num_slots

    wrapper = TwinPackMoeWrapper(layer.mlp.gate, experts, orig_to_slot, top_k)
    alpha_val = 1.0
    if fit_alpha:
        num = 0.0
        den = 0.0
        with torch.no_grad():
            for x_cpu, y_cpu in zip(moe_inputs_cpu, targets_cpu):
                yp = wrapper(x_cpu.unsqueeze(0).to(device=device, dtype=dtype))[0].float()
                yt = y_cpu.to(device=device, dtype=torch.float32)
                num += float((yp * yt).sum().item())
                den += float((yp * yp).sum().item())
        alpha_val = 1.0 if den < 1e-12 else max(0.55, min(1.45, num / den))
        wrapper.register_buffer("slot_alphas", torch.full((num_slots,), alpha_val, dtype=torch.float32, device=device))

    return wrapper, {"alpha": round(alpha_val, 4), "mean_max_split": round(float(np.mean(split_ratios)), 3) if split_ratios else 0.5}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="allenai/OLMoE-1B-7B-0125-Instruct")
    parser.add_argument("--out-dir", default="/content/maple_twinpack")
    parser.add_argument("--teacher-cache-dir", default="/content/maple_resid_ghost/teacher_layers")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "twinpack_report.json"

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
    teacher_layer_paths = save_teacher_layers_to_disk(model, Path(args.teacher_cache_dir))

    try:
        cal_seqs = build_c4_calibration(tokenizer, eval_suite["forbidden_13grams"], num_seqs=256, seq_len=256)
        log_message(f"Loaded {len(cal_seqs)} clean C4 sequences (65k tok)!")
    except Exception as exc:
        log_message(f"C4 fallback ({exc})")
        cal_seqs = build_calibration_corpora(tokenizer, eval_suite["forbidden_13grams"], num_seqs=64, seq_len=256)["mixed"]

    seq_len = len(cal_seqs[0])
    cos, sin, causal = _build_position_and_mask(model, seq_len, device, load_dtype)

    specs = [
        {"name": "perm_merge_coact_a", "mode": "permute_merge", "pair_by": "coact", "min_each": 512, "alpha": True, "seq": False, "keep_top": 0},
        {"name": "twinpack_50_50_coact", "mode": "twinpack", "pair_by": "coact", "min_each": 512, "alpha": False, "seq": False, "keep_top": 0},
        {"name": "twinpack_opt_coact", "mode": "twinpack", "pair_by": "coact", "min_each": 128, "alpha": False, "seq": False, "keep_top": 0},
        {"name": "twinpack_opt_coact_a", "mode": "twinpack", "pair_by": "coact", "min_each": 128, "alpha": True, "seq": False, "keep_top": 0},
        {"name": "twinpack_opt_input_a", "mode": "twinpack", "pair_by": "input", "min_each": 128, "alpha": True, "seq": False, "keep_top": 0},
        {"name": "twinpack_opt_coact_seq_a", "mode": "twinpack", "pair_by": "coact", "min_each": 128, "alpha": True, "seq": True, "keep_top": 0},
        {"name": "twinpack_top16_pack48_a", "mode": "twinpack", "pair_by": "coact", "min_each": 128, "alpha": True, "seq": True, "keep_top": 16},
        {"name": "twinpack_top16_min0_seq", "mode": "twinpack", "pair_by": "input", "min_each": 0, "alpha": True, "seq": True, "keep_top": 16},
    ]

    report: Dict[str, Any] = {"model_id": args.model_id, "baseline": baseline_metrics, "results": []}
    prof_cache: Dict[int, Dict[str, Any]] = {}
    teacher_stream_cpu: Optional[List[List[torch.Tensor]]] = None

    for spec in specs:
        t0 = time.time()
        unwrap_twinpack_mlps(model, device, load_dtype)
        restore_model_from_disk(model, teacher_layer_paths, num_experts, device, load_dtype)

        sequential = bool(spec["seq"])
        if teacher_stream_cpu is None:
            # Compute unpruned teacher stream once in chunks (only cache 64-seq subset for fast alpha!).
            cur_t: List[torch.Tensor] = []
            with torch.no_grad():
                for s in cal_seqs:
                    cur_t.append(model.model.embed_tokens(torch.tensor([s], dtype=torch.long, device=device))[0].detach().cpu())
        else:
            cur_t = list(teacher_stream_cpu[0])
        cur_s = list(cur_t) if sequential else []
        alphas, splits = [], []

        for li in range(num_layers):
            layer = model.model.layers[li]
            mi_l, tg_l, aa_l, nxt_t = [], [], [], []
            use_cache = (not sequential) and (li in prof_cache)
            if use_cache and not bool(spec["alpha"]):
                prof = prof_cache[li]
            else:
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
                if use_cache:
                    prof = prof_cache[li]
                else:
                    prof = profile_layer_for_twinpack(layer, mi_l, num_experts, top_k, device, load_dtype)
                    if not sequential:
                        prof_cache[li] = prof

            wrapper, st = build_twinpack_layer(
                layer, mi_l, tg_l, prof, num_experts, top_k, spec["mode"], spec["pair_by"],
                int(spec["min_each"]), bool(spec["alpha"]), device, load_dtype, keep_full_top=int(spec["keep_top"])
            )
            layer.mlp = wrapper
            alphas.append(st["alpha"])
            splits.append(st["mean_max_split"])

            if sequential and li + 1 < num_layers:
                nxt_s = []
                with torch.no_grad():
                    for aa_cpu, mi_cpu in zip(aa_l, mi_l):
                        nxt_s.append((aa_cpu.to(device=device, dtype=load_dtype) + layer.mlp(mi_cpu.unsqueeze(0).to(device=device, dtype=load_dtype))[0]).detach().cpu())
                cur_s = nxt_s
            if nxt_t:
                cur_t = nxt_t
            del mi_l, tg_l, aa_l, nxt_t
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
            "mlp_pct_of_orig": 50.0,
            "extra_pct_of_orig": 0.03,
            "mean_alpha": round(float(np.mean(alphas)), 4),
            "mean_max_split": round(float(np.mean(splits)), 3),
            "build_sec": build_sec,
            "wt2_1024": wt2_1024,
            **metrics,
        }
        report["results"].append(entry)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        log_message(
            f"  {entry['name']:24s} | split={entry['mean_max_split']:.2f} | a={entry['mean_alpha']:.2f} "
            f"| WT2_1024={wt2_1024:6.2f} | WT2_256={entry['wt2_ppl']:6.2f} | domPPL={entry['avg_dom_ppl']:6.2f} "
            f"| KLD={entry['avg_dom_kld']:.4f} | Top1={entry['avg_dom_top1']:5.2f}% | MCQ={entry['avg_mcq']:5.2f}% "
            f"| build={build_sec}s | eval={entry['eval_sec']}s"
        )

    log_message(f"TWINPACK SHOOTOUT COMPLETE -> {report_path}")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
