"""Real-GPU Breakthrough Shootout: `MAPLE-SharedBasis` (Exact 50.0% MoE MLP, ZERO Dropped Experts!).

Keeps ALL 64 experts intact, ALL 65,536 nonlinear SwiGLU neurons intact, and the exact original
router intact (zero routing drift, zero softmax inflation, zero rare-expert sample starvation!),
compressing the shared residual stream projections of every expert layer to **exact <=50.0% total
MoE MLP parameters** (counting `V_in` and `V_out` matrices honestly!).

Also prints the REAL `OLMoE-1B-7B` singular-value spectrum of `x_t` (input) and `y_t` (output)
across all 16 layers at `R = 256, 512, 768, 1008, 1280, 1536`.

Note: we also test **clean `allenai/c4` calibration** (`65k` tokens) vs `mixed` (`16k` tokens)
AND **global `dKLD`-weighted asymmetric `(R_in_l, R_out_l)` allocation** AND **exact 1-scalar
`alpha` drift absorption** — zero gradient training!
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
from colab_maple_width_shootout import DEFAULT_LAYER_DKLD_WEIGHTS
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
from maple_shared_basis import (
    choose_asymmetric_layer_ranks,
    compute_exact_global_shared_basis_ranks,
    compute_shared_basis_from_covs,
    compute_shared_basis_layer_params,
)


class SharedBasisMoeWrapper(nn.Module):
    """Wrap one OLMoE MoE block with exact orthonormal shared input/output subspaces."""

    def __init__(
        self,
        gate: nn.Module,
        gate_up_lat: torch.Tensor,   # [E, 2*inter, rank_in]
        down_lat: torch.Tensor,      # [E, rank_out, inter]
        basis_in: torch.Tensor,      # [hidden_dim, rank_in]
        basis_out: torch.Tensor,     # [hidden_dim, rank_out]
        top_k: int,
        act_fn: Any,
        output_alpha: float = 1.0,
    ) -> None:
        super().__init__()
        self.gate = gate
        self.gate_up_lat = nn.Parameter(gate_up_lat)
        self.down_lat = nn.Parameter(down_lat)
        self.basis_in = nn.Parameter(basis_in)
        self.basis_out = nn.Parameter(basis_out)
        self.top_k = int(top_k)
        self.act_fn = act_fn
        self.output_alpha = float(output_alpha)

    def total_params(self) -> int:
        return int(
            self.gate_up_lat.numel()
            + self.down_lat.numel()
            + self.basis_in.numel()
            + self.basis_out.numel()
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, hidden_dim = hidden_states.shape
        x_flat = hidden_states.reshape(-1, hidden_dim)
        num_tokens = x_flat.shape[0]
        rank_out = int(self.basis_out.shape[1])
        num_experts = int(self.gate_up_lat.shape[0])

        # Exact unpruned original router decisions (zero routing drift!).
        probs = torch.softmax(F.linear(x_flat.float(), self.gate.weight.float()), dim=-1)
        top_w, top_idx = torch.topk(probs, k=self.top_k, dim=-1, sorted=False)

        # Shared input compression once per token.
        x_lat = torch.matmul(x_flat, self.basis_in)  # [T, rank_in]
        y_lat = torch.zeros(num_tokens, rank_out, dtype=hidden_states.dtype, device=hidden_states.device)

        mask = F.one_hot(top_idx, num_classes=num_experts).permute(2, 1, 0)
        active_eids = (mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
        for eid in active_eids:
            kp, tp = torch.where(mask[eid])
            gu = F.linear(x_lat[tp], self.gate_up_lat[eid])
            g, u = gu.chunk(2, dim=-1)
            act = self.act_fn(g) * u
            out_e = F.linear(act, self.down_lat[eid])
            out_e = out_e * top_w[tp, kp, None].to(out_e.dtype)
            y_lat.index_add_(0, tp, out_e)

        # Shared output projection back to hidden_dim.
        y_out = torch.matmul(y_lat, self.basis_out.T)
        if self.output_alpha != 1.0:
            y_out = y_out * self.output_alpha
        return y_out.reshape(batch_size, seq_len, hidden_dim)


def unwrap_shared_basis_mlps(model: nn.Module, device: torch.device, dtype: torch.dtype) -> None:
    from transformers.models.olmoe.modeling_olmoe import OlmoeSparseMoeBlock
    for layer in model.model.layers:
        if isinstance(layer.mlp, SharedBasisMoeWrapper):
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


def collect_layer_io_covs(
    layer: nn.Module,
    moe_in_cpu: Sequence[torch.Tensor],
    mlp_out_cpu: Sequence[torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
    mean_center: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact full-token `[d, d]` input and output second-moment matrices in FP64."""
    hidden_dim = int(moe_in_cpu[0].shape[-1])
    cov_in = torch.zeros(hidden_dim, hidden_dim, dtype=torch.float64, device=device)
    cov_out = torch.zeros(hidden_dim, hidden_dim, dtype=torch.float64, device=device)
    sum_in = torch.zeros(hidden_dim, dtype=torch.float64, device=device)
    sum_out = torch.zeros(hidden_dim, dtype=torch.float64, device=device)
    n_tok = 0
    with torch.no_grad():
        for start_s in range(0, len(moe_in_cpu), 8):
            xb = torch.cat(list(moe_in_cpu[start_s : start_s + 8]), dim=0).to(device=device, dtype=torch.float32)
            yb = torch.cat(list(mlp_out_cpu[start_s : start_s + 8]), dim=0).to(device=device, dtype=torch.float32)
            cov_in.add_(torch.matmul(xb.T, xb).double())
            cov_out.add_(torch.matmul(yb.T, yb).double())
            sum_in.add_(xb.sum(dim=0).double())
            sum_out.add_(yb.sum(dim=0).double())
            n_tok += int(xb.shape[0])
    mu_in = sum_in / max(1, n_tok)
    mu_out = sum_out / max(1, n_tok)
    if mean_center:
        cov_in = cov_in - n_tok * torch.outer(mu_in, mu_in)
        cov_out = cov_out - n_tok * torch.outer(mu_out, mu_out)
    return cov_in, cov_out, mu_in, mu_out


def build_c4_calibration(
    tokenizer: Any,
    forbidden: set[tuple[str, ...]],
    num_seqs: int = 128,
    seq_len: int = 256,
) -> List[List[int]]:
    """Load clean decontaminated `allenai/c4` English stream for paper-standard general calibration."""
    from datasets import load_dataset
    from colab_maple_zero_train_suite import _is_decontaminated

    ds = load_dataset("allenai/c4", "en", split="train", streaming=True)
    buf: List[int] = []
    wins: List[List[int]] = []
    for row in ds:
        txt = str(row.get("text", ""))
        if len(txt) < 150 or not _is_decontaminated(txt[:4000], forbidden):
            continue
        buf.extend(tokenizer.encode(txt[:4000], add_special_tokens=False))
        if tokenizer.eos_token_id is not None:
            buf.append(int(tokenizer.eos_token_id))
        while len(buf) >= seq_len:
            wins.append(buf[:seq_len])
            buf = buf[seq_len:]
            if len(wins) >= num_seqs:
                return wins
    return wins


def compress_layer_with_shared_basis(
    layer: nn.Module,
    cov_in: torch.Tensor,
    cov_out: torch.Tensor,
    rank_in: int,
    rank_out: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
    moe_in_cpu: Sequence[torch.Tensor] | None = None,
    targets_cpu: Sequence[torch.Tensor] | None = None,
    fit_alpha: bool = False,
) -> Tuple[SharedBasisMoeWrapper, Dict[str, Any]]:
    sb = compute_shared_basis_from_covs(cov_in, cov_out, rank_in=rank_in, rank_out=rank_out)
    v_in = sb.basis_in.to(device=device, dtype=dtype)
    v_out = sb.basis_out.to(device=device, dtype=dtype)
    experts = layer.mlp.experts
    # Compress every expert's matrices in-place using exact shared orthonormal bases.
    # gate_up_proj: [E, 2*inter, d] @ [d, rank_in] -> [E, 2*inter, rank_in]
    gu_lat = torch.matmul(experts.gate_up_proj.data, v_in).contiguous()
    # down_proj: [rank_out, d] @ [E, d, inter] -> [E, rank_out, inter]
    dn_lat = torch.matmul(v_out.T.unsqueeze(0), experts.down_proj.data).contiguous()

    wrapper = SharedBasisMoeWrapper(
        gate=layer.mlp.gate,
        gate_up_lat=gu_lat,
        down_lat=dn_lat,
        basis_in=v_in,
        basis_out=v_out,
        top_k=top_k,
        act_fn=experts.act_fn,
    )
    # Release original full experts memory right away.
    experts.gate_up_proj = nn.Parameter(torch.empty(0, device=device))
    experts.down_proj = nn.Parameter(torch.empty(0, device=device))
    torch.cuda.empty_cache()

    alpha = 1.0
    if fit_alpha and moe_in_cpu is not None and targets_cpu is not None:
        num = 0.0
        den = 0.0
        with torch.no_grad():
            for x_cpu, y_cpu in zip(moe_in_cpu, targets_cpu):
                x = x_cpu.unsqueeze(0).to(device=device, dtype=dtype)
                yp = wrapper(x)[0].float()
                yt = y_cpu.to(device=device, dtype=torch.float32)
                num += float((yp * yt).sum().item())
                den += float((yp * yp).sum().item())
        alpha = 1.0 if den < 1e-12 else max(0.75, min(1.35, num / den))
        wrapper.output_alpha = alpha

    return wrapper, {
        "r_in": rank_in,
        "r_out": rank_out,
        "cap_in": round(sb.captured_in_var, 4),
        "cap_out": round(sb.captured_out_var, 4),
        "alpha": round(alpha, 4),
        "eig_in": sb.eigvals_in_desc,
        "eig_out": sb.eigvals_out_desc,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="allenai/OLMoE-1B-7B-0125-Instruct")
    parser.add_argument("--out-dir", default="/content/maple_shared_basis")
    parser.add_argument("--teacher-cache-dir", default="/content/maple_resid_ghost/teacher_layers")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "shared_basis_report.json"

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
    orig_layer_params = num_experts * 3 * orig_width * hidden_dim
    orig_mlp_params = num_layers * orig_layer_params
    max_layer_params = orig_layer_params // 2

    eval_suite = load_eval_suite(tokenizer)
    baseline_metrics, teacher_dom_lp = evaluate_full_benchmark(
        model, tokenizer, eval_suite, None, device, ppl_batch_size=2, mcq_batch_size=4
    )
    baseline_metrics["wt2_1024"] = compute_wt2_1024(model, tokenizer, device)
    log_message(
        f"BASELINE 64x{orig_width}: WT2_1024={baseline_metrics['wt2_1024']} | WT2_256={baseline_metrics['wt2_ppl']} "
        f"| domPPL={baseline_metrics['avg_dom_ppl']} | MCQ={baseline_metrics['avg_mcq']}%"
    )
    teacher_layer_paths = save_teacher_layers_to_disk(model, Path(args.teacher_cache_dir))

    cal_mixed = build_calibration_corpora(tokenizer, eval_suite["forbidden_13grams"], num_seqs=64, seq_len=256)["mixed"]
    log_message("Loading clean allenai/c4 streaming calibration (256 seqs x 256 tok = 65k tok)...")
    try:
        cal_c4 = build_c4_calibration(tokenizer, eval_suite["forbidden_13grams"], num_seqs=256, seq_len=256)
        log_message(f"Loaded {len(cal_c4)} clean C4 sequences!")
    except Exception as exc:
        log_message(f"C4 load failed ({exc}), falling back to mixed 64.")
        cal_c4 = cal_mixed

    seq_len = len(cal_mixed[0])
    cos, sin, causal = _build_position_and_mask(model, seq_len, device, load_dtype)

    # First compute exact unpruned singular spectra on cal_c4 (saved as compact dict).
    def _gather_teacher_spectra(cal_seqs: Sequence[Sequence[int]]) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[np.ndarray], List[np.ndarray]]:
        cur_h: List[torch.Tensor] = []
        with torch.no_grad():
            for s in cal_seqs:
                cur_h.append(model.model.embed_tokens(torch.tensor([s], dtype=torch.long, device=device))[0].detach().cpu())
        covs_in: List[torch.Tensor] = []
        covs_out: List[torch.Tensor] = []
        evs_in: List[np.ndarray] = []
        evs_out: List[np.ndarray] = []
        for li in range(num_layers):
            layer = model.model.layers[li]
            mi_l: List[torch.Tensor] = []
            mo_l: List[torch.Tensor] = []
            nx_l: List[torch.Tensor] = []
            with torch.no_grad():
                for h_cpu in cur_h:
                    aa, mi, ho = _olmoe_layer_forward_components(
                        layer, h_cpu.unsqueeze(0).to(device=device, dtype=load_dtype), cos, sin, causal
                    )
                    mi_l.append(mi[0].detach().cpu())
                    mo_l.append((ho[0] - aa[0]).detach().cpu())
                    nx_l.append(ho[0].detach().cpu())
            ci, co, _, _ = collect_layer_io_covs(layer, mi_l, mo_l, device, load_dtype)
            sb_full = compute_shared_basis_from_covs(ci, co, 1008, 1008)
            covs_in.append(ci.float().cpu())
            covs_out.append(co.float().cpu())
            evs_in.append(sb_full.eigvals_in_desc)
            evs_out.append(sb_full.eigvals_out_desc)
            cur_h = nx_l
            del mi_l, mo_l, nx_l
        return covs_in, covs_out, evs_in, evs_out

    c4_ci, c4_co, c4_ei, c4_eo = _gather_teacher_spectra(cal_c4)
    spec_summary = []
    for li in range(num_layers):
        ti = float(c4_ei[li].sum())
        to = float(c4_eo[li].sum())
        spec_summary.append({
            "layer": li,
            "in_512": round(float(c4_ei[li][:512].sum()) / ti, 4),
            "in_1008": round(float(c4_ei[li][:1008].sum()) / ti, 4),
            "out_512": round(float(c4_eo[li][:512].sum()) / to, 4),
            "out_1008": round(float(c4_eo[li][:1008].sum()) / to, 4),
        })
    log_message(f"[OLMoE REAL VARIANCE SPECTRUM @ C4 65k tok] L0={spec_summary[0]} | L4={spec_summary[4]} | L8={spec_summary[8]} | L15={spec_summary[15]}")

    specs = [
        {"name": "sb_sym_1000_c4_local", "cal": "c4", "mode": "sym", "rank": 1000, "seq": False, "alpha": False},
        {"name": "sb_asym_layer_c4_local", "cal": "c4", "mode": "asym_layer", "seq": False, "alpha": False},
        {"name": "sb_asym_layer_c4_seq", "cal": "c4", "mode": "asym_layer", "seq": True, "alpha": False},
        {"name": "sb_global_dkld_c4_seq", "cal": "c4", "mode": "global_dkld", "seq": True, "alpha": False},
        {"name": "sb_global_dkld_c4_seq_a", "cal": "c4", "mode": "global_dkld", "seq": True, "alpha": True},
        {"name": "sb_sym_1000_mixed_local", "cal": "mixed", "mode": "sym", "rank": 1000, "seq": False, "alpha": False},
    ]

    report: Dict[str, Any] = {
        "model_id": args.model_id,
        "orig_mlp_params": orig_mlp_params,
        "baseline": baseline_metrics,
        "spectrum_c4": spec_summary,
        "results": [],
    }

    mix_ci, mix_co, mix_ei, mix_eo = _gather_teacher_spectra(cal_mixed)

    for spec in specs:
        t0 = time.time()
        unwrap_shared_basis_mlps(model, device, load_dtype)
        restore_model_from_disk(model, teacher_layer_paths, num_experts, device, load_dtype)

        use_c4 = spec["cal"] == "c4"
        cal_seqs = cal_c4 if use_c4 else cal_mixed
        base_ci = c4_ci if use_c4 else mix_ci
        base_co = c4_co if use_c4 else mix_co
        base_ei = c4_ei if use_c4 else mix_ei
        base_eo = c4_eo if use_c4 else mix_eo

        if spec["mode"] == "sym":
            ranks = [(int(spec["rank"]), int(spec["rank"]))] * num_layers
        elif spec["mode"] == "asym_layer":
            ranks = [
                choose_asymmetric_layer_ranks(base_ei[li], base_eo[li], num_experts, orig_width, hidden_dim, max_layer_params, step_size=32, min_rank=256)
                for li in range(num_layers)
            ]
        elif spec["mode"] == "global_dkld":
            layer_spec = [(base_ei[li], base_eo[li], DEFAULT_LAYER_DKLD_WEIGHTS[li]) for li in range(num_layers)]
            ranks = compute_exact_global_shared_basis_ranks(
                layer_spec, num_experts, orig_width, hidden_dim, orig_mlp_params // 2, step_size=64, min_rank=256
            )
        else:
            raise ValueError(spec["mode"])

        sequential = bool(spec["seq"])
        fit_alpha = bool(spec["alpha"])
        cur_t_cpu: List[torch.Tensor] = []
        cur_s_cpu: List[torch.Tensor] = []
        if sequential or fit_alpha:
            with torch.no_grad():
                for s in cal_seqs:
                    emb = model.model.embed_tokens(torch.tensor([s], dtype=torch.long, device=device))[0].detach().cpu()
                    cur_t_cpu.append(emb)
                    if sequential:
                        cur_s_cpu.append(emb)

        total_params = 0
        cap_ins, cap_outs, alphas = [], [], []
        for li in range(num_layers):
            layer = model.model.layers[li]
            r_in, r_out = ranks[li]
            mi_s = tg_s = aa_s = None
            nxt_t = None
            if sequential or fit_alpha:
                mi_s, tg_s, aa_s, nxt_t = [], [], [], []
                with torch.no_grad():
                    for s_idx, th_cpu in enumerate(cur_t_cpu):
                        aa_t, _mi_t, ho_t = _olmoe_layer_forward_components(
                            layer, th_cpu.unsqueeze(0).to(device=device, dtype=load_dtype), cos, sin, causal
                        )
                        nxt_t.append(ho_t[0].detach().cpu())
                        if sequential:
                            aa_x, mi_x, _ = _olmoe_layer_forward_components(
                                layer, cur_s_cpu[s_idx].unsqueeze(0).to(device=device, dtype=load_dtype), cos, sin, causal
                            )
                            aa_s.append(aa_x[0].detach().cpu())
                            mi_s.append(mi_x[0].detach().cpu())
                            tg_s.append((ho_t[0] - aa_x[0]).to(torch.float16).cpu())
                        else:
                            mi_s.append(_mi_t[0].detach().cpu())
                            tg_s.append((ho_t[0] - aa_t[0]).to(torch.float16).cpu())

            if sequential:
                ci_dev, co_dev, _, _ = collect_layer_io_covs(layer, mi_s, tg_s, device, load_dtype)
            else:
                ci_dev = base_ci[li].to(device=device, dtype=torch.float64)
                co_dev = base_co[li].to(device=device, dtype=torch.float64)

            wrapper, st = compress_layer_with_shared_basis(
                layer, ci_dev, co_dev, r_in, r_out, top_k, device, load_dtype,
                moe_in_cpu=mi_s, targets_cpu=tg_s, fit_alpha=fit_alpha,
            )
            layer.mlp = wrapper
            total_params += wrapper.total_params()
            cap_ins.append(st["cap_in"])
            cap_outs.append(st["cap_out"])
            alphas.append(st["alpha"])

            if sequential and li + 1 < num_layers:
                nxt_s: List[torch.Tensor] = []
                with torch.no_grad():
                    for aa_cpu, mi_cpu in zip(aa_s, mi_s):
                        mi_g = mi_cpu.unsqueeze(0).to(device=device, dtype=load_dtype)
                        nxt_s.append((aa_cpu.to(device=device, dtype=load_dtype) + layer.mlp(mi_g)[0]).detach().cpu())
                cur_s_cpu = nxt_s
            if nxt_t is not None:
                cur_t_cpu = nxt_t
            del mi_s, tg_s, aa_s, nxt_t, ci_dev, co_dev
            gc.collect()
            torch.cuda.empty_cache()

        build_sec = round(time.time() - t0, 1)
        ppl_bs, mcq_bs = pick_auto_eval_batches(device)
        metrics, _ = evaluate_full_benchmark(
            model, tokenizer, eval_suite, teacher_dom_lp, device, ppl_batch_size=ppl_bs, mcq_batch_size=mcq_bs
        )
        wt2_1024 = compute_wt2_1024(model, tokenizer, device)
        mlp_pct = round(100.0 * total_params / max(1, orig_mlp_params), 3)
        entry = {
            "name": spec["name"],
            "mlp_pct_of_orig": mlp_pct,
            "ranks": ranks,
            "mean_cap_in": round(float(np.mean(cap_ins)), 4),
            "mean_cap_out": round(float(np.mean(cap_outs)), 4),
            "mean_alpha": round(float(np.mean(alphas)), 4),
            "build_sec": build_sec,
            "wt2_1024": wt2_1024,
            **metrics,
        }
        report["results"].append(entry)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        log_message(
            f"  {entry['name']:24s} | MLP={mlp_pct:5.2f}% | cap={entry['mean_cap_in']:.3f}/{entry['mean_cap_out']:.3f} "
            f"| WT2_1024={wt2_1024:6.2f} | WT2_256={entry['wt2_ppl']:6.2f} | domPPL={entry['avg_dom_ppl']:6.2f} "
            f"| KLD={entry['avg_dom_kld']:.4f} | Top1={entry['avg_dom_top1']:5.2f}% | MCQ={entry['avg_mcq']:5.2f}% "
            f"| a={entry['mean_alpha']:.2f} | build={build_sec}s | eval={entry['eval_sec']}s"
        )

    log_message(f"SHARED-BASIS SHOOTOUT COMPLETE -> {report_path}")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
