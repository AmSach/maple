"""Real-GPU Breakthrough Shootout: `MAPLE-OutBasis` (Dense 50% MLP) & `SparseGPT / Wanda 2:4` (50% NNZ).

Two clean, strictly separated exact-50% zero-training tracks on `allenai/OLMoE-1B-7B-0125-Instruct`:

TRACK 1 - Dense Zero-Mask Structural Compression (`<= 50.00%` total MLP params counting `V_out`!):
  All `gate_up_proj` weights stay 100% FULL (ZERO pre-SwiGLU distortion, unlike `SharedBasis`
  which collapsed to `WT2_1024 = 116-162`!). Only `down_proj` is folded into a shared orthonormal
  output subspace `V_out`, spending the saved budget on **+6 to +13 extra FULL nonlinear experts**:
  1. `outbasis_r1024_38e_a`    : `R_out=1024` + `38` full experts (`50.00%` MLP) + `alpha_e`
  2. `outbasis_r768_40e_a`     : `R_out=768`  + `40` full experts (`49.87%` MLP) + `alpha_e`
  3. `outbasis_r512_42e_a`     : `R_out=512`  + `42` full experts (`49.48%` MLP) + `alpha_e`
  4. `outbasis_r512_42e_gam_a` : `R_out=512`  + `42` experts + RMSNorm-`gamma` `V_out` + `alpha_e`
  5. `outbasis_r512_64w608`    : ALL `64` experts intact (`width=608`, `R_out=512`, `49.70%` MLP!)
  6. `outbasis_dp_40e_a`       : `40` full experts + `dKLD`-weighted per-layer `R_out` (`sum <= 50%`!)
  7. `outbasis_r256_45e_a`     : `R_out=256`  + `45` full experts (`49.93%` MLP) + `alpha_e`

TRACK 2 - Exact 50.0% Non-Zero Weights Sparsity (clearly labeled separate `2:4` / `50%` track!):
  8. `wanda_24_c4`             : Faithful `Wanda 2:4` hardware semi-structured sparsity (all `64E x 1024`)
  9. `sparsegpt_24_c4`         : Faithful `SparseGPT 2:4` block-Cholesky OBS (all `64E x 1024`)
 10. `sparsegpt_50_unstruct`   : Faithful `SparseGPT 50%` unstructured reference floor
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

from colab_maple_fn_novice_shootout import _apply_alpha_inplace, compute_wt2_1024
from colab_maple_resid_ghost_v2 import pick_auto_eval_batches
from colab_maple_shared_basis_shootout import build_c4_calibration
from colab_maple_width_shootout import DEFAULT_LAYER_DKLD_WEIGHTS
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
from maple_out_basis import (
    choose_max_kept_experts_for_out_basis,
    choose_max_width_for_out_basis,
    compute_out_basis_params,
    fit_orthonormal_output_basis,
    solve_layer_out_basis_budget_dp,
)
from maple_seq_compensate import SequentialCompConfig
from maple_sparse24 import apply_sparsegpt_cholesky_batched, apply_wanda_magnitude_mask
from maple_v2_solver import solve_layer_pruning


class OutBasisMoeWrapper(nn.Module):
    """Wrap one OLMoE MoE block with FULL `gate_up` and `V_out`-compressed `down_proj`.

    Zero pre-SwiGLU distortion! Computes `y_lat = experts_lat(x)` (`[T, rank_out]`) and
    projects back to residual stream with ONE tiny shared matmul `y_lat @ basis_out.T`.
    """

    def __init__(
        self,
        gate: nn.Module,
        gate_up_proj: torch.Tensor,  # [K, 2*W, d]
        down_lat: torch.Tensor,      # [K, rank_out, W]
        basis_out: torch.Tensor,     # [d, rank_out]
        top_k: int,
        act_fn: Any,
        expert_alphas: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.gate = gate
        self.gate_up_proj = nn.Parameter(gate_up_proj)
        self.down_lat = nn.Parameter(down_lat)
        self.basis_out = nn.Parameter(basis_out)
        self.top_k = int(top_k)
        self.act_fn = act_fn
        self.register_buffer("expert_alphas", expert_alphas.float() if expert_alphas is not None else None)

    def total_params(self) -> int:
        return int(self.gate_up_proj.numel() + self.down_lat.numel() + self.basis_out.numel())

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hidden_dim = hidden_states.shape
        x_flat = hidden_states.reshape(-1, hidden_dim)
        num_tokens = x_flat.shape[0]
        num_kept = int(self.gate_up_proj.shape[0])
        rank_out = int(self.basis_out.shape[1])

        probs = torch.softmax(F.linear(x_flat.float(), self.gate.weight.float()), dim=-1)
        top_w, top_idx = torch.topk(probs, k=min(self.top_k, num_kept), dim=-1, sorted=False)
        mask = F.one_hot(top_idx, num_classes=num_kept).permute(2, 1, 0)
        y_lat = torch.zeros(num_tokens, rank_out, dtype=hidden_states.dtype, device=hidden_states.device)
        alphas = self.expert_alphas.to(device=x_flat.device) if self.expert_alphas is not None else None
        active_eids = (mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
        for eid in active_eids:
            kp, tp = torch.where(mask[eid])
            gu = F.linear(x_flat[tp], self.gate_up_proj[eid])
            g, u = gu.chunk(2, dim=-1)
            act = self.act_fn(g) * u
            out_e = F.linear(act, self.down_lat[eid])
            wt = top_w[tp, kp]
            if alphas is not None:
                wt = wt * alphas[eid]
            y_lat.index_add_(0, tp, (out_e * wt[:, None].to(out_e.dtype)))
        y_out = torch.matmul(y_lat, self.basis_out.T)
        return y_out.reshape(bsz, seq_len, hidden_dim)


def unwrap_outbasis_mlps(model: nn.Module, device: torch.device, dtype: torch.dtype) -> None:
    from transformers.models.olmoe.modeling_olmoe import OlmoeSparseMoeBlock
    for layer in model.model.layers:
        if isinstance(layer.mlp, OutBasisMoeWrapper):
            gate = layer.mlp.gate
            layer.mlp = None
            with torch.device("meta"):
                restored = OlmoeSparseMoeBlock(model.config)
            restored.gate = gate
            restored.experts.gate_up_proj = nn.Parameter(torch.empty(0, device=device, dtype=dtype))
            restored.experts.down_proj = nn.Parameter(torch.empty(0, device=device, dtype=dtype))
            restored.experts.num_experts = 0
            layer.mlp = restored
    gc.collect()
    torch.cuda.empty_cache()


def _fit_outbasis_expert_alphas(
    wrapper: OutBasisMoeWrapper,
    moe_in_cpu: Sequence[torch.Tensor],
    targets_cpu: Sequence[torch.Tensor],
    ridge_frac: float,
    device: torch.device,
    dtype: torch.dtype,
    alpha_min: float = 0.50,
    alpha_max: float = 1.65,
) -> float:
    """Closed-form per-expert scalar `alpha_e` inside `V_out`-compressed latent space!"""
    num_kept = int(wrapper.gate_up_proj.shape[0])
    v_out = wrapper.basis_out.float()
    g_aa = torch.zeros(num_kept, num_kept, dtype=torch.float64, device=device)
    b_vec = torch.zeros(num_kept, dtype=torch.float64, device=device)

    with torch.no_grad():
        for x_cpu, y_cpu in zip(moe_in_cpu, targets_cpu):
            x = x_cpu.to(device=device, dtype=dtype)
            # Project target once into V_out coordinates (exact equivalence because V_out is orthonormal!).
            y_lat_t = torch.matmul(y_cpu.to(device=device, dtype=torch.float32), v_out)
            num_t = x.shape[0]
            probs = torch.softmax(F.linear(x.float(), wrapper.gate.weight.float()), dim=-1)
            tw, ti = torch.topk(probs, k=min(wrapper.top_k, num_kept), dim=-1, sorted=False)
            mask = F.one_hot(ti, num_classes=num_kept).permute(2, 1, 0)
            active_eids = (mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
            # Accumulate per-expert outputs on tokens cleanly.
            e_outs = []
            e_ids = []
            for eid in active_eids:
                kp, tp = torch.where(mask[eid])
                gu = F.linear(x[tp], wrapper.gate_up_proj[eid])
                g, u = gu.chunk(2, dim=-1)
                ye = F.linear(wrapper.act_fn(g) * u, wrapper.down_lat[eid]).float() * tw[tp, kp, None]
                b_vec[eid] += float((ye * y_lat_t[tp]).sum().item())
                e_outs.append((tp, ye))
                e_ids.append(eid)
            # Exact sparse pairwise dot matrix using token-indexed tensor.
            full_lat = torch.zeros(num_t, num_kept, int(v_out.shape[1]), dtype=torch.float32, device=device)
            for eid, (tp, ye) in zip(e_ids, e_outs):
                full_lat[tp, eid] += ye
            # Contract over (T, R_out): [K, K]
            flat = full_lat.permute(1, 0, 2).reshape(num_kept, -1)
            g_aa.add_(torch.matmul(flat, flat.T).double())

    mean_diag = max(float(g_aa.diagonal().mean().item()), 1e-12)
    lam = max(float(ridge_frac) * mean_diag, 1e-10)
    eye_k = torch.eye(num_kept, dtype=torch.float64, device=device)
    ones_k = torch.ones(num_kept, dtype=torch.float64, device=device)
    alphas = torch.linalg.solve(g_aa + lam * eye_k, b_vec + lam * ones_k)
    alphas = torch.clamp(alphas, min=alpha_min, max=alpha_max).float()
    wrapper.expert_alphas = alphas
    return float(alphas.mean().item())


def _collect_layer_out_cov(
    mlp_outs_cpu: Sequence[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    h_dim = int(mlp_outs_cpu[0].shape[-1])
    cov = torch.zeros(h_dim, h_dim, dtype=torch.float64, device=device)
    with torch.no_grad():
        for s_i in range(0, len(mlp_outs_cpu), 8):
            y = torch.cat(list(mlp_outs_cpu[s_i : s_i + 8]), dim=0).to(device=device, dtype=torch.float32)
            cov.add_(torch.matmul(y.T, y).double())
    return cov


def apply_sparsity_to_layer(
    layer: nn.Module,
    moe_in_cpu: Sequence[torch.Tensor],
    num_experts: int,
    top_k: int,
    method: str,  # "wanda_24" | "sparsegpt_24" | "sparsegpt_50"
    device: torch.device,
    dtype: torch.dtype,
) -> float:
    """Apply exact 50% NNZ sparsity (`2:4` or unstructured) to all experts in one layer."""
    experts = layer.mlp.experts
    gate_w = layer.mlp.gate.weight.float()
    hidden_dim = int(experts.down_proj.shape[1])
    inter_dim = int(experts.down_proj.shape[2])
    n_m = (2, 4) if "24" in method else None
    use_sgpt = "sparsegpt" in method

    # Accumulate exact per-expert Hessians on CPU (`1` layer at a time).
    cov_x = [torch.zeros(hidden_dim, hidden_dim, dtype=torch.float32) if use_sgpt else torch.zeros(hidden_dim, dtype=torch.float32) for _ in range(num_experts)]
    cov_a = [torch.zeros(inter_dim, inter_dim, dtype=torch.float32) if use_sgpt else torch.zeros(inter_dim, dtype=torch.float32) for _ in range(num_experts)]

    with torch.no_grad():
        for s_i in range(0, len(moe_in_cpu), 8):
            x = torch.cat(list(moe_in_cpu[s_i : s_i + 8]), dim=0).to(device=device, dtype=dtype)
            probs = torch.softmax(F.linear(x.float(), gate_w), dim=-1)
            _tw, ti = torch.topk(probs, k=top_k, dim=-1, sorted=False)
            mask = F.one_hot(ti, num_classes=num_experts).permute(2, 1, 0)
            active_eids = (mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
            for eid in active_eids:
                _kp, tp = torch.where(mask[eid])
                xs = x[tp].float()
                gu = F.linear(x[tp], experts.gate_up_proj[eid])
                g, u = gu.chunk(2, dim=-1)
                act = (experts.act_fn(g) * u).float()
                if use_sgpt:
                    cov_x[eid].add_(torch.matmul(xs.T, xs).cpu())
                    cov_a[eid].add_(torch.matmul(act.T, act).cpu())
                else:
                    cov_x[eid].add_(xs.pow(2).sum(dim=0).cpu())
                    cov_a[eid].add_(act.pow(2).sum(dim=0).cpu())

    zeros = 0
    total = 0
    batch_e = 4
    if use_sgpt:
        for e0 in range(0, num_experts, batch_e):
            e1 = min(e0 + batch_e, num_experts)
            hx_chunk = torch.stack([cov_x[e] for e in range(e0, e1)], dim=0).to(device)
            ha_chunk = torch.stack([cov_a[e] for e in range(e0, e1)], dim=0).to(device)
            gu_new = apply_sparsegpt_cholesky_batched(experts.gate_up_proj.data[e0:e1], hx_chunk, sparsity=0.5, n_m_pattern=n_m, block_size=128, damp_frac=0.01)
            dn_new = apply_sparsegpt_cholesky_batched(experts.down_proj.data[e0:e1], ha_chunk, sparsity=0.5, n_m_pattern=n_m, block_size=128, damp_frac=0.01)
            experts.gate_up_proj.data[e0:e1] = gu_new
            experts.down_proj.data[e0:e1] = dn_new
            zeros += int((gu_new == 0).sum().item() + (dn_new == 0).sum().item())
            total += int(gu_new.numel() + dn_new.numel())
            del hx_chunk, ha_chunk
    else:
        for eid in range(num_experts):
            gu_new = apply_wanda_magnitude_mask(experts.gate_up_proj.data[eid], cov_x[eid].to(device), sparsity=0.5, n_m_pattern=n_m)
            dn_new = apply_wanda_magnitude_mask(experts.down_proj.data[eid], cov_a[eid].to(device), sparsity=0.5, n_m_pattern=n_m)
            experts.gate_up_proj.data[eid] = gu_new
            experts.down_proj.data[eid] = dn_new
            zeros += int((gu_new == 0).sum().item() + (dn_new == 0).sum().item())
            total += int(gu_new.numel() + dn_new.numel())
    del cov_x, cov_a
    return 100.0 * zeros / max(1, total)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="allenai/OLMoE-1B-7B-0125-Instruct")
    parser.add_argument("--out-dir", default="/content/maple_outbasis_sparse24")
    parser.add_argument("--teacher-cache-dir", default="/content/maple_resid_ghost/teacher_layers")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "outbasis_sparse24_report.json"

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
    teacher_layer_paths = save_teacher_layers_to_disk(model, Path(args.teacher_cache_dir))

    try:
        cal_seqs = build_c4_calibration(tokenizer, eval_suite["forbidden_13grams"], num_seqs=128, seq_len=512)
        log_message(f"Loaded {len(cal_seqs)}x512 clean C4 sequences (65k tok)!")
    except Exception as exc:
        log_message(f"C4 fallback ({exc})")
        cal_seqs = build_calibration_corpora(tokenizer, eval_suite["forbidden_13grams"], num_seqs=64, seq_len=256)["mixed"]

    seq_len = len(cal_seqs[0])
    cos, sin, causal = _build_position_and_mask(model, seq_len, device, load_dtype)

    # Precompute C4 teacher output eigenvalue spectra once for OutBasis-DP.
    layer_out_eigs: List[np.ndarray] = []
    cur_h = [model.model.embed_tokens(torch.tensor([s], dtype=torch.long, device=device))[0].detach().cpu() for s in cal_seqs]
    with torch.no_grad():
        for li in range(num_layers):
            layer = model.model.layers[li]
            outs_l, nxt_h = [], []
            for h_cpu in cur_h:
                aa, _mi, ho = _olmoe_layer_forward_components(
                    layer, h_cpu.unsqueeze(0).to(device=device, dtype=load_dtype), cos, sin, causal
                )
                outs_l.append((ho[0] - aa[0]).detach().cpu())
                nxt_h.append(ho[0].detach().cpu())
            cov_o = _collect_layer_out_cov(outs_l, device)
            ev, _ = torch.linalg.eigh(0.5 * (cov_o + cov_o.T))
            layer_out_eigs.append(torch.clamp(ev, min=0.0).flip(dims=[0]).cpu().numpy())
            cur_h = nxt_h
            del outs_l, nxt_h, cov_o
    del cur_h
    dp_ranks_40e = solve_layer_out_basis_budget_dp(
        layer_out_eigs, DEFAULT_LAYER_DKLD_WEIGHTS, 40, orig_width, hidden_dim, orig_mlp_params // 2
    )
    log_message(f"[OutBasis-DP 40E ranks] {dp_ranks_40e}")

    specs = [
        {"name": "outbasis_r1024_38e_a", "track": "dense_outbasis", "r_out": 1024, "mode": "experts", "gam": False},
        {"name": "outbasis_r768_40e_a", "track": "dense_outbasis", "r_out": 768, "mode": "experts", "gam": False},
        {"name": "outbasis_r512_42e_a", "track": "dense_outbasis", "r_out": 512, "mode": "experts", "gam": False},
        {"name": "outbasis_r512_42e_gam_a", "track": "dense_outbasis", "r_out": 512, "mode": "experts", "gam": True},
        {"name": "outbasis_r512_64w608", "track": "dense_outbasis", "r_out": 512, "mode": "width64", "gam": False},
        {"name": "outbasis_dp_40e_a", "track": "dense_outbasis", "r_list": dp_ranks_40e, "mode": "dp40", "gam": False},
        {"name": "outbasis_r256_45e_a", "track": "dense_outbasis", "r_out": 256, "mode": "experts", "gam": False},
        {"name": "wanda_24_c4", "track": "sparse_24", "sp_method": "wanda_24"},
        {"name": "sparsegpt_24_c4", "track": "sparse_24", "sp_method": "sparsegpt_24"},
        {"name": "sparsegpt_50_unstruct", "track": "sparse_50_unstruct", "sp_method": "sparsegpt_50"},
    ]

    report: Dict[str, Any] = {
        "model_id": args.model_id,
        "orig_mlp_params": orig_mlp_params,
        "baseline": baseline_metrics,
        "dp_ranks_40e": dp_ranks_40e,
        "results": [],
    }

    for spec in specs:
        t0 = time.time()
        unwrap_outbasis_mlps(model, device, load_dtype)
        restore_model_from_disk(model, teacher_layer_paths, num_experts, device, load_dtype)

        cur_t = [model.model.embed_tokens(torch.tensor([s], dtype=torch.long, device=device))[0].detach().cpu() for s in cal_seqs]
        cur_s = list(cur_t)
        total_params = 0
        caps_out, alphas = [], []
        zero_pct = 0.0

        for li in range(num_layers):
            layer = model.model.layers[li]
            mi_s, tg_s, aa_s, nxt_t = [], [], [], []
            with torch.no_grad():
                for s_idx, th_cpu in enumerate(cur_t):
                    _, _, ho_t = _olmoe_layer_forward_components(
                        layer, th_cpu.unsqueeze(0).to(device=device, dtype=load_dtype), cos, sin, causal
                    )
                    nxt_t.append(ho_t[0].detach().cpu())
                    aa_x, mi_x, _ = _olmoe_layer_forward_components(
                        layer, cur_s[s_idx].unsqueeze(0).to(device=device, dtype=load_dtype), cos, sin, causal
                    )
                    aa_s.append(aa_x[0].detach().cpu())
                    mi_s.append(mi_x[0].detach().cpu())
                    tg_s.append((ho_t[0] - aa_x[0]).to(torch.float16).cpu())

            if spec["track"] == "dense_outbasis":
                r_out = int(spec["r_list"][li]) if spec["mode"] == "dp40" else int(spec["r_out"])
                cov_o = _collect_layer_out_cov(tg_s, device)
                c_gamma = None
                if spec.get("gam", False):
                    c_gamma = model.model.layers[li + 1].input_layernorm.weight.detach() if li + 1 < num_layers else model.model.norm.weight.detach()
                v_out_f, cap_o = fit_orthonormal_output_basis(cov_o, r_out, consumer_gamma=c_gamma)
                v_out = v_out_f.to(device=device, dtype=load_dtype)
                caps_out.append(cap_o)

                if spec["mode"] == "width64":
                    w_keep = choose_max_width_for_out_basis(num_experts, hidden_dim, r_out, max_layer_params, align=16)
                    # Wanda-rank neurons per expert using exact activation energy.
                    diag_sq = torch.zeros(num_experts, orig_width, dtype=torch.float64, device=device)
                    gate_w = layer.mlp.gate.weight.float()
                    with torch.no_grad():
                        for s_i in range(0, len(mi_s), 8):
                            xb = torch.cat(mi_s[s_i : s_i + 8], dim=0).to(device=device, dtype=load_dtype)
                            probs = torch.softmax(F.linear(xb.float(), gate_w), dim=-1)
                            tw, ti = torch.topk(probs, k=top_k, dim=-1, sorted=False)
                            mask = F.one_hot(ti, num_classes=num_experts).permute(2, 1, 0)
                            for eid in (mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist():
                                kp, tp = torch.where(mask[eid])
                                g, u = F.linear(xb[tp], layer.mlp.experts.gate_up_proj[eid]).chunk(2, dim=-1)
                                act = (layer.mlp.experts.act_fn(g) * u).float() * tw[tp, kp, None]
                                diag_sq[eid].add_(act.pow(2).sum(dim=0).double())
                    new_gu = torch.empty((num_experts, 2 * w_keep, hidden_dim), dtype=load_dtype, device=device)
                    new_dn_lat = torch.empty((num_experts, r_out, w_keep), dtype=load_dtype, device=device)
                    for eid in range(num_experts):
                        dn_e = layer.mlp.experts.down_proj.data[eid]
                        sc = diag_sq[eid] * dn_e.float().pow(2).sum(dim=0).double()
                        k_idx = torch.sort(torch.topk(sc, k=w_keep, largest=True).indices).values
                        gu_e = layer.mlp.experts.gate_up_proj.data[eid]
                        new_gu[eid, :w_keep] = gu_e[k_idx]
                        new_gu[eid, w_keep:] = gu_e[orig_width + k_idx]
                        new_dn_lat[eid] = torch.matmul(v_out.T, dn_e[:, k_idx])
                    layer.mlp.experts.gate_up_proj = nn.Parameter(torch.empty(0, device=device))
                    layer.mlp.experts.down_proj = nn.Parameter(torch.empty(0, device=device))
                    torch.cuda.empty_cache()
                    wrapper = OutBasisMoeWrapper(layer.mlp.gate, new_gu, new_dn_lat, v_out, top_k, layer.mlp.experts.act_fn)
                    # Light global drift scalar.
                    num_a = den_a = 0.0
                    with torch.no_grad():
                        for xc, yc in zip(mi_s, tg_s):
                            yp = wrapper(xc.unsqueeze(0).to(device=device, dtype=load_dtype))[0].float()
                            yt = yc.to(device=device, dtype=torch.float32)
                            num_a += float((yp * yt).sum().item())
                            den_a += float((yp * yp).sum().item())
                    a_s = 1.0 if den_a < 1e-12 else max(0.70, min(1.40, num_a / den_a))
                    wrapper.expert_alphas = torch.full((num_experts,), a_s, dtype=torch.float32, device=device)
                    alphas.append(a_s)
                else:
                    k_keep = 40 if spec["mode"] == "dp40" else choose_max_kept_experts_for_out_basis(
                        num_experts, orig_width, hidden_dim, r_out, max_layer_params
                    )
                    stats_e, _ = _profile_layer_on_inputs(layer, mi_s, num_experts, top_k, False, device, load_dtype)
                    keep_idx = solve_layer_pruning(stats_e, target_experts=k_keep, method="maple_v2_gram", normalize_passes=False).keep_indices
                    idx_t = torch.tensor(keep_idx, dtype=torch.long, device=device)
                    layer.mlp.gate.weight = nn.Parameter(layer.mlp.gate.weight.data[idx_t].contiguous())
                    layer.mlp.gate.num_experts = k_keep
                    new_gu = layer.mlp.experts.gate_up_proj.data[idx_t].contiguous()
                    new_dn_lat = torch.matmul(v_out.T.unsqueeze(0), layer.mlp.experts.down_proj.data[idx_t]).contiguous()
                    layer.mlp.experts.gate_up_proj = nn.Parameter(torch.empty(0, device=device))
                    layer.mlp.experts.down_proj = nn.Parameter(torch.empty(0, device=device))
                    torch.cuda.empty_cache()
                    wrapper = OutBasisMoeWrapper(layer.mlp.gate, new_gu, new_dn_lat, v_out, top_k, layer.mlp.experts.act_fn)
                    a_mean = _fit_outbasis_expert_alphas(wrapper, mi_s, tg_s, 0.005, device, load_dtype)
                    alphas.append(a_mean)

                layer.mlp = wrapper
                total_params += wrapper.total_params()
            else:
                z_pct = apply_sparsity_to_layer(layer, mi_s, num_experts, top_k, spec["sp_method"], device, load_dtype)
                zero_pct += z_pct / num_layers
                total_params += int(orig_layer_params // 2)

            if li + 1 < num_layers:
                nxt_s = []
                with torch.no_grad():
                    for aa_cpu, mi_cpu in zip(aa_s, mi_s):
                        nxt_s.append((aa_cpu.to(device=device, dtype=load_dtype) + layer.mlp(mi_cpu.unsqueeze(0).to(device=device, dtype=load_dtype))[0]).detach().cpu())
                cur_s = nxt_s
            cur_t = nxt_t
            del mi_s, tg_s, aa_s, nxt_t
            gc.collect()
            torch.cuda.empty_cache()

        build_sec = round(time.time() - t0, 1)
        ppl_bs, mcq_bs = pick_auto_eval_batches(device)
        metrics, _ = evaluate_full_benchmark(
            model, tokenizer, eval_suite, teacher_dom_lp, device, ppl_batch_size=ppl_bs, mcq_batch_size=mcq_bs
        )
        wt2_1024 = compute_wt2_1024(model, tokenizer, device)
        mlp_pct = round(100.0 * total_params / max(1, orig_mlp_params), 3) if spec["track"] == "dense_outbasis" else round(100.0 - zero_pct, 2)
        entry = {
            "name": spec["name"],
            "track": spec["track"],
            "mlp_or_nnz_pct": mlp_pct,
            "mean_cap_out": round(float(np.mean(caps_out)), 4) if caps_out else None,
            "mean_alpha": round(float(np.mean(alphas)), 4) if alphas else 1.0,
            "build_sec": build_sec,
            "wt2_1024": wt2_1024,
            **metrics,
        }
        report["results"].append(entry)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        log_message(
            f"  {entry['name']:24s} | {spec['track']:14s} | {mlp_pct:5.2f}% | capO={entry['mean_cap_out']} "
            f"| WT2_1024={wt2_1024:6.2f} | WT2_256={entry['wt2_ppl']:6.2f} | domPPL={entry['avg_dom_ppl']:6.2f} "
            f"| KLD={entry['avg_dom_kld']:.4f} | Top1={entry['avg_dom_top1']:5.2f}% | MCQ={entry['avg_mcq']:5.2f}% "
            f"| a={entry['mean_alpha']:.2f} | build={build_sec}s | eval={entry['eval_sec']}s"
        )

    log_message(f"OUTBASIS + SPARSE24 SHOOTOUT COMPLETE -> {report_path}")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
