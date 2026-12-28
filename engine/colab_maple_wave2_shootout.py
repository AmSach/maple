"""Wave 2 Breakthrough Shootout: `MAPLE-SharedCore`, `MAPLE-CrossOBS`, and `MAPLE-SwiGLU-Harvest`.

Tests three genuinely novel zero-training MoE compression architectures at **EXACT 50.00%
MoE MLP capacity (`32,768` SwiGLU neurons/layer, ZERO gradient training)**:
  1. `obs_64x512_gcv_cross`     : `64 x 512` OBS+GCV + coupled Cross-Expert Gauss-Seidel pass!
  2. `shared_512_routed_504`    : `512` always-on Shared SwiGLU Core + `64 x 504` routed (`= 32,768`!)
  3. `shared_1024_routed_496`   : `1024` always-on Shared SwiGLU Core + `64 x 496` routed (`= 32,768`!)
  4. `shared_2048_routed_480`   : `2048` always-on Shared SwiGLU Core + `64 x 480` routed (`= 32,768`!)
  5. `trackB_31e_harv_1024`     : `31 x 1024` kept + `1024` harvested nonlinear SwiGLU Ghost (`= 32,768`!)
  6. `trackB_32e_harv_1024`     : `32 x 1024` kept + `1024` harvested nonlinear SwiGLU Ghost (`+1.56%` MLP, vs `33E`)
  7. `trackB_33e_maple_seq`     : fair `33 x 1024` pure-pruning baseline for row 6!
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

from colab_maple_fn_novice_shootout import compute_wt2_1024, profile_layer_fn_and_euclid
from colab_maple_resid_ghost_v2 import pick_auto_eval_batches
from colab_maple_width_shootout import (
    load_or_build_layer_grams,
    slice_layer_uniform_width,
)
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
from maple_shared_and_cross import (
    HarvestedSwiGLUGhost,
    apply_cross_expert_gauss_seidel_step,
    fit_harvested_swiglu_down_proj_gcv,
    rank_and_harvest_swiglu_neurons,
)
from maple_v2_solver import solve_layer_pruning


class SharedOrGhostSwiGLUWrapper(nn.Module):
    """Wrap one OLMoE MoE block adding either an always-on Shared Core OR dropped-mass SwiGLU Ghost."""

    def __init__(
        self,
        orig_mlp: nn.Module,
        shared_core: Optional[HarvestedSwiGLUGhost] = None,
        keep_indices: Optional[Sequence[int]] = None,
        num_experts_orig: int = 64,
        top_k: int = 8,
        dropped_ghost: Optional[HarvestedSwiGLUGhost] = None,
    ) -> None:
        super().__init__()
        self.gate = orig_mlp.gate
        self.experts = orig_mlp.experts
        self.shared_core = shared_core
        self.dropped_ghost = dropped_ghost
        self.top_k = int(top_k)
        self.num_experts_orig = int(num_experts_orig)
        if keep_indices is not None:
            self.keep_indices = [int(i) for i in keep_indices]
            orig_to_local = torch.full((num_experts_orig,), -1, dtype=torch.long)
            for loc, orig in enumerate(self.keep_indices):
                orig_to_local[orig] = loc
            self.register_buffer("keep_mask_bool", orig_to_local >= 0)
            self.register_buffer("orig_to_local_buf", orig_to_local)
        else:
            self.keep_indices = None
            self.keep_mask_bool = None
            self.orig_to_local_buf = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.keep_indices is None:
            # Track A: all 64 experts stay intact + optional always-on Shared SwiGLU Core.
            b, s, d = hidden_states.shape
            x_flat = hidden_states.reshape(-1, d)
            probs = torch.softmax(F.linear(x_flat, self.gate.weight).float(), dim=-1)
            tw, ti = torch.topk(probs, k=self.top_k, dim=-1, sorted=False)
            routed_out = self.experts(x_flat, ti, tw.to(hidden_states.dtype)).reshape(b, s, d)
            if self.shared_core is not None:
                sc_out = self.shared_core.forward_tensor(x_flat).reshape(b, s, d)
                return routed_out + sc_out
            return routed_out

        # Track B: keep subset of full experts + optional dropped-mass-gated nonlinear SwiGLU Ghost.
        b, s, d = hidden_states.shape
        x_flat = hidden_states.reshape(-1, d)
        probs = torch.softmax(F.linear(x_flat, self.gate.weight).float(), dim=-1)
        tw, ti = torch.topk(probs, k=self.top_k, dim=-1, sorted=False)
        keep_mask = self.keep_mask_bool.to(x_flat.device)
        orig_to_local = self.orig_to_local_buf.to(x_flat.device)
        is_kept = keep_mask[ti]
        num_kept = len(self.keep_indices)
        safe_local = torch.where(is_kept, orig_to_local[ti], torch.full_like(ti, num_kept))
        kept_w = torch.where(is_kept, tw, torch.zeros_like(tw)).to(hidden_states.dtype)
        out_flat = self.experts(x_flat, safe_local, kept_w)
        if self.dropped_ghost is not None:
            drop_mask = ~is_kept
            if drop_mask.any():
                drop_mass = torch.where(drop_mask, tw, torch.zeros_like(tw)).sum(dim=-1)
                out_flat = out_flat + self.dropped_ghost.forward_tensor(x_flat, scale=drop_mass)
        return out_flat.reshape(b, s, d)


def unwrap_wave2_mlps(model: nn.Module) -> None:
    from transformers.models.olmoe.modeling_olmoe import OlmoeSparseMoeBlock
    for layer in model.model.layers:
        if isinstance(layer.mlp, SharedOrGhostSwiGLUWrapper):
            restored = OlmoeSparseMoeBlock(model.config)
            restored.gate = layer.mlp.gate
            restored.experts = layer.mlp.experts
            layer.mlp = restored


def _run_shared_core_layer(
    layer: nn.Module,
    moe_in_cpu: Sequence[torch.Tensor],
    targets_cpu: Sequence[torch.Tensor],
    grams_cpu: Sequence[torch.Tensor],
    tok_counts: np.ndarray,
    shared_m: int,
    routed_w: int,
    num_experts: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[HarvestedSwiGLUGhost, Dict[str, Any]]:
    # Step 1: Harvest top `shared_m` diverse SwiGLU neurons across all 64 experts.
    div_cap = max(8, (shared_m * 2) // num_experts)
    _picked, gu_sh, _dn_init = rank_and_harvest_swiglu_neurons(
        layer.mlp.experts, list(range(num_experts)), grams_cpu, shared_m, device, dtype, diversity_per_expert_cap=div_cap
    )
    # Step 2: Fit always-on `shared.down_proj` via exact GCV Ridge against FULL unpruned MoE output.
    dn_sh, _lam_sh, _rel_sh = fit_harvested_swiglu_down_proj_gcv(gu_sh, moe_in_cpu, targets_cpu, device, dtype)
    shared_core = HarvestedSwiGLUGhost(gate_up_proj=gu_sh, down_proj=dn_sh)

    # Step 3: Slice every routed expert to `routed_w` via exact OBS+GCV.
    stat = slice_layer_uniform_width(layer, grams_cpu, tok_counts, routed_w, "obs_gcv", device, dtype, block_size=32)

    # Step 4: Coupled Cross-Expert Gauss-Seidel pass on `routed experts` against residual `Y_full - Y_shared`!
    res_targets_cpu: List[torch.Tensor] = []
    with torch.no_grad():
        for x_cpu, y_cpu in zip(moe_in_cpu, targets_cpu):
            x = x_cpu.to(device=device, dtype=dtype)
            y_sh = shared_core.forward_tensor(x).float()
            res_targets_cpu.append((y_cpu.to(device=device, dtype=torch.float32) - y_sh).to(torch.float16).cpu())
    gs_stat = apply_cross_expert_gauss_seidel_step(layer, moe_in_cpu, res_targets_cpu, num_experts, top_k, device, dtype)
    return shared_core, {**stat, **gs_stat}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="allenai/OLMoE-1B-7B-0125-Instruct")
    parser.add_argument("--out-dir", default="/content/maple_wave2")
    parser.add_argument("--teacher-cache-dir", default="/content/maple_resid_ghost/teacher_layers")
    parser.add_argument("--gram-cache-dir", default="/content/maple_width_obs/gram_cache_64")
    parser.add_argument("--num-cal", type=int, default=64)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "wave2_report.json"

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
    hidden_dim = int(model.config.hidden_size)
    orig_mlp_params = num_layers * num_experts * orig_width * 3 * hidden_dim

    eval_suite = load_eval_suite(tokenizer)
    cal_seqs = build_calibration_corpora(tokenizer, eval_suite["forbidden_13grams"], num_seqs=args.num_cal, seq_len=256)["mixed"]

    baseline_metrics, teacher_dom_lp = evaluate_full_benchmark(
        model, tokenizer, eval_suite, None, device, ppl_batch_size=2, mcq_batch_size=4
    )
    baseline_metrics["wt2_1024"] = compute_wt2_1024(model, tokenizer, device)
    teacher_layer_paths = save_teacher_layers_to_disk(model, Path(args.teacher_cache_dir))

    gram_dir = Path(args.gram_cache_dir)
    seq_len = len(cal_seqs[0])
    cos, sin, causal = _build_position_and_mask(model, seq_len, device, load_dtype)

    specs = [
        {"name": "obs_64x512_gcv_cross2", "kind": "cross", "routed_w": 512, "shared_m": 0, "gs_steps": 2},
        {"name": "shared_512_routed_504", "kind": "shared", "routed_w": 504, "shared_m": 512},
        {"name": "shared_1024_routed_496", "kind": "shared", "routed_w": 496, "shared_m": 1024},
        {"name": "shared_2048_routed_480", "kind": "shared", "routed_w": 480, "shared_m": 2048},
        {"name": "trackB_31e_harv_1024", "kind": "harvest", "keep_e": 31, "harvest_m": 1024},
        {"name": "trackB_32e_harv_1024", "kind": "harvest", "keep_e": 32, "harvest_m": 1024},
    ]

    report: Dict[str, Any] = {"model_id": args.model_id, "baseline": baseline_metrics, "results": []}

    for spec in specs:
        t0 = time.time()
        unwrap_wave2_mlps(model)
        restore_model_from_disk(model, teacher_layer_paths, num_experts, device, load_dtype)

        # Stream teacher hidden states layer-by-layer (tiny ~67 MiB CPU RAM!).
        cur_h_cpu: List[torch.Tensor] = []
        with torch.no_grad():
            for seq in cal_seqs:
                inp = torch.tensor([seq], dtype=torch.long, device=device)
                cur_h_cpu.append(model.model.embed_tokens(inp)[0].detach().cpu())

        active_neurons = 0
        for li in range(num_layers):
            layer = model.model.layers[li]
            moe_in_cpu: List[torch.Tensor] = []
            targets_cpu: List[torch.Tensor] = []
            next_h_cpu: List[torch.Tensor] = []
            with torch.no_grad():
                for h_cpu in cur_h_cpu:
                    aa, mi, ho = _olmoe_layer_forward_components(
                        layer, h_cpu.unsqueeze(0).to(device=device, dtype=load_dtype), cos, sin, causal
                    )
                    moe_in_cpu.append(mi[0].detach().cpu())
                    targets_cpu.append((ho[0] - aa[0]).to(torch.float16).cpu())
                    next_h_cpu.append(ho[0].detach().cpu())

            grams_cpu, tok_counts = load_or_build_layer_grams(
                layer, moe_in_cpu, gram_dir / f"layer_{li:02d}.pt", num_experts, top_k, device, load_dtype
            )

            kind = spec["kind"]
            if kind == "cross":
                slice_layer_uniform_width(layer, grams_cpu, tok_counts, spec["routed_w"], "obs_gcv", device, load_dtype, 32)
                for _step in range(int(spec["gs_steps"])):
                    apply_cross_expert_gauss_seidel_step(layer, moe_in_cpu, targets_cpu, num_experts, top_k, device, load_dtype)
                active_neurons += num_experts * int(spec["routed_w"])
            elif kind == "shared":
                shared_core, _st = _run_shared_core_layer(
                    layer, moe_in_cpu, targets_cpu, grams_cpu, tok_counts,
                    int(spec["shared_m"]), int(spec["routed_w"]), num_experts, top_k, device, load_dtype
                )
                layer.mlp = SharedOrGhostSwiGLUWrapper(layer.mlp, shared_core=shared_core, num_experts_orig=num_experts, top_k=top_k)
                active_neurons += num_experts * int(spec["routed_w"]) + int(spec["shared_m"])
            elif kind == "harvest":
                keep_e = int(spec["keep_e"])
                harvest_m = int(spec["harvest_m"])
                # Select kept full experts with winning Euclidean MAPLE v2 Gram!
                after_attn_cpu = [(nh - tg).to(torch.float16) for nh, tg in zip(next_h_cpu, targets_cpu)]
                gamma = model.model.layers[li + 1].input_layernorm.weight.detach().float() if li + 1 < num_layers else model.model.norm.weight.detach().float()
                eps = float(model.config.rms_norm_eps)
                euc_stats, _, _, _ = profile_layer_fn_and_euclid(layer, after_attn_cpu, moe_in_cpu, gamma, eps, num_experts, top_k, device, load_dtype)
                keep_idx = solve_layer_pruning(euc_stats, target_experts=keep_e, method="maple_v2_gram", normalize_passes=False).keep_indices
                keep_set = set(keep_idx)
                dropped_eids = [eid for eid in range(num_experts) if eid not in keep_set]

                # Harvest diverse nonlinear SwiGLU neurons from dropped experts BEFORE slicing them!
                div_cap = max(8, (harvest_m * 2) // max(1, len(dropped_eids)))
                _picked, gu_h, _dn_init = rank_and_harvest_swiglu_neurons(
                    layer.mlp.experts, dropped_eids, grams_cpu, harvest_m, device, load_dtype, diversity_per_expert_cap=div_cap
                )

                # Compute exact dropped-expert output targets & drop-mass gate per token.
                drop_targets_cpu: List[torch.Tensor] = []
                drop_masses_cpu: List[torch.Tensor] = []
                gate_w = layer.mlp.gate.weight.float()
                keep_mask_t = torch.zeros(num_experts, dtype=torch.bool, device=device)
                keep_mask_t[torch.tensor(keep_idx, dtype=torch.long, device=device)] = True
                with torch.no_grad():
                    for x_cpu in moe_in_cpu:
                        x = x_cpu.to(device=device, dtype=load_dtype)
                        probs = torch.softmax(F.linear(x.float(), gate_w), dim=-1)
                        tw, ti = torch.topk(probs, k=top_k, dim=-1, sorted=False)
                        d_mask = ~keep_mask_t[ti]
                        d_mass = torch.where(d_mask, tw, torch.zeros_like(tw)).sum(dim=-1)
                        drop_masses_cpu.append(d_mass.cpu())
                        # Compute exact missing dropped sum via sparse mask.
                        d_out = torch.zeros(x.shape[0], hidden_dim, dtype=torch.float32, device=device)
                        for eid in dropped_eids:
                            em = ti == eid
                            if not em.any():
                                continue
                            tp, kp = torch.where(em)
                            gu = F.linear(x[tp], layer.mlp.experts.gate_up_proj[eid])
                            g, u = gu.chunk(2, dim=-1)
                            y_e = F.linear(layer.mlp.experts.act_fn(g) * u, layer.mlp.experts.down_proj[eid]).float() * tw[tp, kp, None]
                            d_out.index_add_(0, tp, y_e)
                        drop_targets_cpu.append(d_out.to(torch.float16).cpu())

                # Slice kept full experts OFF GPU first to maximize free VRAM, then fit Ghost GCV Ridge!
                idx_t = torch.tensor(keep_idx, dtype=torch.long, device=device)
                new_gu = layer.mlp.experts.gate_up_proj.data[idx_t].contiguous()
                new_dn = layer.mlp.experts.down_proj.data[idx_t].contiguous()
                layer.mlp.experts.gate_up_proj = nn.Parameter(torch.empty(0, device=device))
                layer.mlp.experts.down_proj = nn.Parameter(torch.empty(0, device=device))
                torch.cuda.empty_cache()
                layer.mlp.experts.gate_up_proj = nn.Parameter(new_gu)
                layer.mlp.experts.down_proj = nn.Parameter(new_dn)

                dn_h, _lam_h, _rel_h = fit_harvested_swiglu_down_proj_gcv(
                    gu_h, moe_in_cpu, drop_targets_cpu, device, load_dtype, scale_cpu=drop_masses_cpu
                )
                ghost = HarvestedSwiGLUGhost(gate_up_proj=gu_h, down_proj=dn_h)
                layer.mlp = SharedOrGhostSwiGLUWrapper(
                    layer.mlp, keep_indices=keep_idx, num_experts_orig=num_experts, top_k=top_k, dropped_ghost=ghost
                )
                active_neurons += keep_e * orig_width + harvest_m
                del drop_targets_cpu, drop_masses_cpu, after_attn_cpu

            cur_h_cpu = next_h_cpu
            del grams_cpu, moe_in_cpu, targets_cpu, next_h_cpu
            gc.collect()
            torch.cuda.empty_cache()

        build_sec = round(time.time() - t0, 1)
        ppl_bs, mcq_bs = pick_auto_eval_batches(device)
        metrics, _ = evaluate_full_benchmark(
            model, tokenizer, eval_suite, teacher_dom_lp, device, ppl_batch_size=ppl_bs, mcq_batch_size=mcq_bs
        )
        wt2_1024 = compute_wt2_1024(model, tokenizer, device)
        mlp_pct = round(100.0 * (active_neurons * 3 * hidden_dim) / max(1, orig_mlp_params), 3)
        entry = {
            "name": spec["name"],
            "active_neurons_total": active_neurons,
            "mlp_pct_of_orig": mlp_pct,
            "build_sec": build_sec,
            "wt2_1024": wt2_1024,
            **metrics,
        }
        report["results"].append(entry)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        log_message(
            f"  {entry['name']:24s} | MLP={mlp_pct:5.2f}% | WT2_1024={wt2_1024:6.2f} | WT2_256={entry['wt2_ppl']:6.2f} "
            f"| domPPL={entry['avg_dom_ppl']:6.2f} | KLD={entry['avg_dom_kld']:.4f} | Top1={entry['avg_dom_top1']:5.2f}% "
            f"| MCQ={entry['avg_mcq']:5.2f}% | build={build_sec}s | eval={entry['eval_sec']}s"
        )

    log_message(f"WAVE 2 SHOOTOUT COMPLETE -> {report_path}")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
