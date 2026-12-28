"""Real-GPU Breakthrough Shootout: `MAPLE-ClusterBasis` (Oblique `W_gu`-Weighted Subspaces) & `SVD-LLM`.

Compresses `allenai/OLMoE-1B-7B-0125-Instruct` to **exact <= 50.00% total MoE MLP parameters**
(counting ALL basis matrices honestly, **ZERO dropped experts**, **ZERO dropped SwiGLU neurons**,
**ZERO routing drift**, **ZERO gradient training**):
  1. `cb_c1_oblique_asym`     : `C=1` oblique `W_gu`-weighted input + PCA output (`R_in/R_out` asym)
  2. `cb_c4_pca_asym`         : `C=4` balanced clusters, per-cluster PCA input/output
  3. `cb_c4_oblique_asym`     : `C=4` balanced clusters, oblique `W_gu`-weighted input + PCA output
  4. `cb_c4_oblique_seq_a`    : `C=4` oblique + sequential stream + per-cluster 1-scalar `alpha_c`
  5. `cb_c8_oblique_asym`     : `C=8` balanced clusters, oblique `W_gu`-weighted input + PCA output
  6. `cb_c8_oblique_seq_a`    : `C=8` oblique + sequential stream + per-cluster 1-scalar `alpha_c`
  7. `cb_c64_svdllm_local`    : `C=64` per-expert Cholesky-whitened SVD-LLM (`r_gu=512, r_dn=340`)
  8. `cb_c4_oblique_gam_seq`  : `C=4` oblique + consumer-RMSNorm-`gamma`-weighted `V_out` + seq + `alpha_c`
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
from colab_maple_shared_basis_shootout import build_c4_calibration, unwrap_shared_basis_mlps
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
from maple_cluster_basis import (
    choose_cluster_asymmetric_ranks,
    cluster_experts_balanced_cosine,
    compute_weighted_input_basis,
)
from maple_shared_basis import compress_matrix_svd_llm


class ClusterBasisMoeWrapper(nn.Module):
    """Wrap one OLMoE MoE block with `C` specialist oblique input/output subspace bases."""

    def __init__(
        self,
        gate: nn.Module,
        clusters: Sequence[Sequence[int]],
        enc_in_list: Sequence[torch.Tensor],       # C x [hidden_dim, r_in]
        basis_out_list: Sequence[torch.Tensor],    # C x [hidden_dim, r_out]
        gate_up_lat: torch.Tensor,                 # [E, 2*inter, r_in]
        down_lat: torch.Tensor,                    # [E, r_out, inter]
        top_k: int,
        act_fn: Any,
        cluster_alphas: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.gate = gate
        self.top_k = int(top_k)
        self.act_fn = act_fn
        self.num_clusters = len(clusters)
        self.enc_ins = nn.ParameterList([nn.Parameter(t) for t in enc_in_list])
        self.basis_outs = nn.ParameterList([nn.Parameter(t) for t in basis_out_list])
        self.gate_up_lat = nn.Parameter(gate_up_lat)
        self.down_lat = nn.Parameter(down_lat)
        self.clusters = [list(c) for c in clusters]
        if cluster_alphas is not None:
            self.cluster_alphas = [float(a) for a in cluster_alphas]
        else:
            self.cluster_alphas = [1.0] * self.num_clusters

    def total_params(self) -> int:
        p = int(self.gate_up_lat.numel() + self.down_lat.numel())
        for t in self.enc_ins:
            p += int(t.numel())
        for t in self.basis_outs:
            p += int(t.numel())
        return p

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hidden_dim = hidden_states.shape
        x_flat = hidden_states.reshape(-1, hidden_dim)
        num_tokens = x_flat.shape[0]
        num_experts = int(self.gate_up_lat.shape[0])

        probs = torch.softmax(F.linear(x_flat.float(), self.gate.weight.float()), dim=-1)
        top_w, top_idx = torch.topk(probs, k=self.top_k, dim=-1, sorted=False)
        mask = F.one_hot(top_idx, num_classes=num_experts).permute(2, 1, 0)
        y_out = torch.zeros(num_tokens, hidden_dim, dtype=hidden_states.dtype, device=hidden_states.device)

        for cid, member_eids in enumerate(self.clusters):
            # Project x into cluster c's input subspace ONCE per token (only if any member active!).
            active_members = [eid for eid in member_eids if bool((mask[eid].sum() > 0).item())]
            if not active_members:
                continue
            enc_c = self.enc_ins[cid]
            bout_c = self.basis_outs[cid]
            rank_out = int(bout_c.shape[1])
            x_lat = torch.matmul(x_flat, enc_c)
            y_lat = torch.zeros(num_tokens, rank_out, dtype=hidden_states.dtype, device=hidden_states.device)
            for eid in active_members:
                kp, tp = torch.where(mask[eid])
                gu = F.linear(x_lat[tp], self.gate_up_lat[eid])
                g, u = gu.chunk(2, dim=-1)
                act = self.act_fn(g) * u
                out_e = F.linear(act, self.down_lat[eid]) * top_w[tp, kp, None].to(x_lat.dtype)
                y_lat.index_add_(0, tp, out_e)
            y_c = torch.matmul(y_lat, bout_c.T)
            if self.cluster_alphas[cid] != 1.0:
                y_c = y_c * self.cluster_alphas[cid]
            y_out = y_out + y_c
        return y_out.reshape(bsz, seq_len, hidden_dim)


class PerExpertSvdLlmMoeWrapper(nn.Module):
    """Wrap one OLMoE MoE block with exact per-expert Cholesky-whitened SVD-LLM factors."""

    def __init__(
        self,
        gate: nn.Module,
        gu_u: torch.Tensor,   # [E, 2*inter, r_gu]
        gu_v: torch.Tensor,   # [E, r_gu, hidden_dim]
        dn_u: torch.Tensor,   # [E, hidden_dim, r_dn]
        dn_v: torch.Tensor,   # [E, r_dn, inter]
        top_k: int,
        act_fn: Any,
    ) -> None:
        super().__init__()
        self.gate = gate
        self.gu_u = nn.Parameter(gu_u)
        self.gu_v = nn.Parameter(gu_v)
        self.dn_u = nn.Parameter(dn_u)
        self.dn_v = nn.Parameter(dn_v)
        self.top_k = int(top_k)
        self.act_fn = act_fn

    def total_params(self) -> int:
        return int(self.gu_u.numel() + self.gu_v.numel() + self.dn_u.numel() + self.dn_v.numel())

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hidden_dim = hidden_states.shape
        x_flat = hidden_states.reshape(-1, hidden_dim)
        num_tokens = x_flat.shape[0]
        num_experts = int(self.gu_u.shape[0])

        probs = torch.softmax(F.linear(x_flat.float(), self.gate.weight.float()), dim=-1)
        top_w, top_idx = torch.topk(probs, k=self.top_k, dim=-1, sorted=False)
        mask = F.one_hot(top_idx, num_classes=num_experts).permute(2, 1, 0)
        y_out = torch.zeros(num_tokens, hidden_dim, dtype=hidden_states.dtype, device=hidden_states.device)
        active_eids = (mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
        for eid in active_eids:
            kp, tp = torch.where(mask[eid])
            h_mid = F.linear(x_flat[tp], self.gu_v[eid])
            gu = F.linear(h_mid, self.gu_u[eid])
            g, u = gu.chunk(2, dim=-1)
            act = self.act_fn(g) * u
            d_mid = F.linear(act, self.dn_v[eid])
            out_e = F.linear(d_mid, self.dn_u[eid]) * top_w[tp, kp, None].to(x_flat.dtype)
            y_out.index_add_(0, tp, out_e)
        return y_out.reshape(bsz, seq_len, hidden_dim)


def unwrap_cb_mlps(model: nn.Module, device: torch.device, dtype: torch.dtype) -> None:
    from transformers.models.olmoe.modeling_olmoe import OlmoeSparseMoeBlock
    for layer in model.model.layers:
        if isinstance(layer.mlp, (ClusterBasisMoeWrapper, PerExpertSvdLlmMoeWrapper)):
            old_gate = layer.mlp.gate
            with torch.device("meta"):
                restored = OlmoeSparseMoeBlock(model.config)
            restored.gate = old_gate
            # Empty materialized shells so restore_model_from_disk populates cleanly.
            restored.experts.gate_up_proj = nn.Parameter(torch.empty(0, device=device, dtype=dtype))
            restored.experts.down_proj = nn.Parameter(torch.empty(0, device=device, dtype=dtype))
            restored.experts.num_experts = 0
            layer.mlp = restored
    unwrap_shared_basis_mlps(model, device, dtype)


def collect_expert_routing_signatures(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    num_experts: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(coact_signatures [E, E], expert_gate_mass [E])` in one fast pass."""
    gate_w = layer.mlp.gate.weight.float()
    coact = torch.zeros(num_experts, num_experts, dtype=torch.float64, device=device)
    gate_mass = torch.zeros(num_experts, dtype=torch.float64, device=device)
    with torch.no_grad():
        for s_i in range(0, len(moe_inputs_cpu), 8):
            x = torch.cat(list(moe_inputs_cpu[s_i : s_i + 8]), dim=0).to(device=device, dtype=dtype)
            probs = torch.softmax(F.linear(x.float(), gate_w), dim=-1)
            tw, ti = torch.topk(probs, k=top_k, dim=-1, sorted=False)
            # Soft binary co-routing matrix weighted by gate mass.
            w_mat = torch.zeros(x.shape[0], num_experts, dtype=torch.float32, device=device)
            w_mat.scatter_add_(1, ti, tw)
            coact.add_(torch.matmul(w_mat.T, w_mat).double())
            gate_mass.add_(w_mat.sum(dim=0).double())
    return coact.cpu().numpy(), gate_mass.cpu().numpy()


def compress_layer_cluster_basis(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    targets_cpu: Sequence[torch.Tensor],
    num_clusters: int,
    rank_in: int,
    rank_out: int,
    top_k: int,
    mode: str,
    consumer_gamma: torch.Tensor | None,
    fit_alpha: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[ClusterBasisMoeWrapper, float, float]:
    """Fit `C` balanced cluster bases strictly on routed tokens & compress all `E` experts."""
    experts = layer.mlp.experts
    gate_w = layer.mlp.gate.weight.float()
    num_experts = int(experts.down_proj.shape[0])
    hidden_dim = int(experts.down_proj.shape[1])

    coact_np, gate_mass_np = collect_expert_routing_signatures(layer, moe_inputs_cpu, num_experts, top_k, device, dtype)
    clusters = cluster_experts_balanced_cosine(coact_np, num_clusters=num_clusters) if num_clusters > 1 else [list(range(num_experts))]
    expert_to_cid = torch.empty(num_experts, dtype=torch.long, device=device)
    for cid, members in enumerate(clusters):
        for eid in members:
            expert_to_cid[eid] = cid

    # Single streaming pass collects exact cluster input & output covariances (in FP64 on GPU!).
    covs_in = [torch.zeros(hidden_dim, hidden_dim, dtype=torch.float64, device=device) for _ in range(num_clusters)]
    covs_out = [torch.zeros(hidden_dim, hidden_dim, dtype=torch.float64, device=device) for _ in range(num_clusters)]
    g_scale = consumer_gamma.to(device=device, dtype=torch.float32) if consumer_gamma is not None else None

    with torch.no_grad():
        for s_i in range(0, len(moe_inputs_cpu), 8):
            x = torch.cat(list(moe_inputs_cpu[s_i : s_i + 8]), dim=0).to(device=device, dtype=dtype)
            probs = torch.softmax(F.linear(x.float(), gate_w), dim=-1)
            tw, ti = torch.topk(probs, k=top_k, dim=-1, sorted=False)
            mask = F.one_hot(ti, num_classes=num_experts).permute(2, 1, 0)
            y_clusters = [torch.zeros(x.shape[0], hidden_dim, dtype=torch.float32, device=device) for _ in range(num_clusters)]
            w_clusters = [torch.zeros(x.shape[0], dtype=torch.float32, device=device) for _ in range(num_clusters)]
            active_eids = (mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
            for eid in active_eids:
                cid = int(expert_to_cid[eid].item())
                kp, tp = torch.where(mask[eid])
                w_sel = tw[tp, kp]
                gu = F.linear(x[tp], experts.gate_up_proj[eid])
                g, u = gu.chunk(2, dim=-1)
                y_e = F.linear(experts.act_fn(g) * u, experts.down_proj[eid]).float() * w_sel[:, None]
                y_clusters[cid].index_add_(0, tp, y_e)
                w_clusters[cid].index_add_(0, tp, w_sel)
            x_f = x.float()
            for cid in range(num_clusters):
                wc = w_clusters[cid]
                if float(wc.sum().item()) <= 1e-8:
                    continue
                xw = x_f * wc.sqrt()[:, None]
                covs_in[cid].add_(torch.matmul(xw.T, xw).double())
                yc = y_clusters[cid]
                if g_scale is not None:
                    yc = yc * g_scale
                covs_out[cid].add_(torch.matmul(yc.T, yc).double())

    # Fit `(enc_in, dec_in_proj, basis_out)` per cluster and project expert weights!
    inter_dim = int(experts.down_proj.shape[2])
    new_gu = torch.empty((num_experts, 2 * inter_dim, rank_in), dtype=dtype, device=device)
    new_dn = torch.empty((num_experts, rank_out, inter_dim), dtype=dtype, device=device)
    enc_list: List[torch.Tensor] = []
    bout_list: List[torch.Tensor] = []
    caps_in, caps_out = [], []

    for cid, members in enumerate(clusters):
        if mode == "oblique":
            # Build exact gate-mass-weighted input operator M_gu = sum_{e in c} p_e W_gu^T W_gu.
            m_gu = torch.zeros(hidden_dim, hidden_dim, dtype=torch.float64, device=device)
            for eid in members:
                wt = max(float(gate_mass_np[eid]), 1e-6)
                w_e = experts.gate_up_proj.data[eid].double()
                m_gu.add_(torch.matmul(w_e.T, w_e), alpha=wt)
            enc_c, dec_c, cap_in = compute_weighted_input_basis(covs_in[cid], m_gu, rank_in=rank_in, mode="oblique")
            del m_gu
        else:
            enc_c, dec_c, cap_in = compute_weighted_input_basis(covs_in[cid], covs_in[cid], rank_in=rank_in, mode="pca")

        co_d = 0.5 * (covs_out[cid] + covs_out[cid].T)
        ev_o, ec_o = torch.linalg.eigh(co_d)
        ev_o = torch.clamp(ev_o, min=0.0).flip(dims=[0])
        ec_o = ec_o.flip(dims=[1])
        bout_raw = ec_o[:, :rank_out].contiguous().float()
        if g_scale is not None:
            # Undo consumer gamma weighting so `basis_out` stays in raw residual stream coordinates.
            inv_g = 1.0 / torch.clamp(g_scale, min=1e-4)
            bout_c = (bout_raw * inv_g[:, None]).to(dtype=dtype, device=device)
            # Re-orthonormalize via QR for clean projection `y_lat @ bout_c.T`.
            bout_c_f, _ = torch.linalg.qr(bout_c.float(), mode="reduced")
            bout_c = bout_c_f.to(dtype=dtype, device=device)
        else:
            bout_c = bout_raw.to(dtype=dtype, device=device)
        cap_out = float(ev_o[:rank_out].sum().item()) / max(float(ev_o.sum().item()), 1e-18)

        enc_list.append(enc_c.to(dtype=dtype, device=device))
        bout_list.append(bout_c)
        caps_in.append(cap_in)
        caps_out.append(cap_out)

        dec_d = dec_c.to(dtype=dtype, device=device)
        for eid in members:
            new_gu[eid] = torch.matmul(experts.gate_up_proj.data[eid], dec_d)
            new_dn[eid] = torch.matmul(bout_c.T, experts.down_proj.data[eid])

    del covs_in, covs_out
    wrapper = ClusterBasisMoeWrapper(
        gate=layer.mlp.gate,
        clusters=clusters,
        enc_in_list=enc_list,
        basis_out_list=bout_list,
        gate_up_lat=new_gu,
        down_lat=new_dn,
        top_k=top_k,
        act_fn=experts.act_fn,
    )

    if fit_alpha:
        # Exact closed-form 1-scalar drift scale per layer (fast, low-variance).
        num = 0.0
        den = 0.0
        with torch.no_grad():
            for x_cpu, y_cpu in zip(moe_inputs_cpu, targets_cpu):
                yp = wrapper(x_cpu.unsqueeze(0).to(device=device, dtype=dtype))[0].float()
                yt = y_cpu.to(device=device, dtype=torch.float32)
                num += float((yp * yt).sum().item())
                den += float((yp * yp).sum().item())
        a_opt = 1.0 if den < 1e-12 else max(0.75, min(1.35, num / den))
        wrapper.cluster_alphas = [a_opt] * num_clusters

    return wrapper, float(np.mean(caps_in)), float(np.mean(caps_out))


def compress_layer_svdllm_per_expert(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    rank_gu: int,
    rank_dn: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
) -> PerExpertSvdLlmMoeWrapper:
    """Exact per-expert Cholesky-whitened SVD-LLM for both `gate_up` and `down_proj`."""
    experts = layer.mlp.experts
    gate_w = layer.mlp.gate.weight.float()
    num_experts = int(experts.down_proj.shape[0])
    hidden_dim = int(experts.down_proj.shape[1])
    inter_dim = int(experts.down_proj.shape[2])

    cov_x = [torch.zeros(hidden_dim, hidden_dim, dtype=torch.float64) for _ in range(num_experts)]
    cov_a = [torch.zeros(inter_dim, inter_dim, dtype=torch.float64) for _ in range(num_experts)]
    with torch.no_grad():
        for s_i in range(0, len(moe_inputs_cpu), 8):
            x = torch.cat(list(moe_inputs_cpu[s_i : s_i + 8]), dim=0).to(device=device, dtype=dtype)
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
                cov_x[eid].add_(torch.matmul(xs.T, xs).cpu().double())
                cov_a[eid].add_(torch.matmul(act.T, act).cpu().double())

    gu_u = torch.empty((num_experts, 2 * inter_dim, rank_gu), dtype=dtype, device=device)
    gu_v = torch.empty((num_experts, rank_gu, hidden_dim), dtype=dtype, device=device)
    dn_u = torch.empty((num_experts, hidden_dim, rank_dn), dtype=dtype, device=device)
    dn_v = torch.empty((num_experts, rank_dn, inter_dim), dtype=dtype, device=device)
    for eid in range(num_experts):
        u_g, v_g = compress_matrix_svd_llm(experts.gate_up_proj.data[eid], cov_x[eid].to(device), rank_gu, damp_frac=0.05)
        u_d, v_d = compress_matrix_svd_llm(experts.down_proj.data[eid], cov_a[eid].to(device), rank_dn, damp_frac=0.05)
        gu_u[eid], gu_v[eid] = u_g.to(dtype), v_g.to(dtype)
        dn_u[eid], dn_v[eid] = u_d.to(dtype), v_d.to(dtype)
    del cov_x, cov_a
    return PerExpertSvdLlmMoeWrapper(layer.mlp.gate, gu_u, gu_v, dn_u, dn_v, top_k, experts.act_fn)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="allenai/OLMoE-1B-7B-0125-Instruct")
    parser.add_argument("--out-dir", default="/content/maple_cluster_basis")
    parser.add_argument("--teacher-cache-dir", default="/content/maple_resid_ghost/teacher_layers")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "cluster_basis_report.json"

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
        cal_c4 = build_c4_calibration(tokenizer, eval_suite["forbidden_13grams"], num_seqs=256, seq_len=256)
        log_message(f"Loaded {len(cal_c4)} clean C4 sequences (65k tok)!")
    except Exception as exc:
        log_message(f"C4 fallback ({exc})")
        cal_c4 = build_calibration_corpora(tokenizer, eval_suite["forbidden_13grams"], num_seqs=64, seq_len=256)["mixed"]

    seq_len = len(cal_c4[0])
    cos, sin, causal = _build_position_and_mask(model, seq_len, device, load_dtype)

    specs = [
        {"name": "cb_c1_oblique_asym", "c": 1, "mode": "oblique", "ratio": 0.65, "seq": False, "alpha": False, "gamma": False},
        {"name": "cb_c4_pca_asym", "c": 4, "mode": "pca", "ratio": 0.65, "seq": False, "alpha": False, "gamma": False},
        {"name": "cb_c4_oblique_asym", "c": 4, "mode": "oblique", "ratio": 0.65, "seq": False, "alpha": False, "gamma": False},
        {"name": "cb_c4_oblique_seq_a", "c": 4, "mode": "oblique", "ratio": 0.65, "seq": True, "alpha": True, "gamma": False},
        {"name": "cb_c8_oblique_asym", "c": 8, "mode": "oblique", "ratio": 0.65, "seq": False, "alpha": False, "gamma": False},
        {"name": "cb_c8_oblique_seq_a", "c": 8, "mode": "oblique", "ratio": 0.65, "seq": True, "alpha": True, "gamma": False},
        {"name": "cb_c64_svdllm_local", "c": 64, "mode": "svdllm", "r_gu": 512, "r_dn": 340},
        {"name": "cb_c4_oblique_gam_seq", "c": 4, "mode": "oblique", "ratio": 0.65, "seq": True, "alpha": True, "gamma": True},
    ]

    report: Dict[str, Any] = {"model_id": args.model_id, "orig_mlp_params": orig_mlp_params, "baseline": baseline_metrics, "results": []}

    for spec in specs:
        t0 = time.time()
        unwrap_cb_mlps(model, device, load_dtype)
        restore_model_from_disk(model, teacher_layer_paths, num_experts, device, load_dtype)

        cur_t: List[torch.Tensor] = []
        with torch.no_grad():
            for s in cal_c4:
                cur_t.append(model.model.embed_tokens(torch.tensor([s], dtype=torch.long, device=device))[0].detach().cpu())
        sequential = bool(spec.get("seq", False))
        cur_s = list(cur_t) if sequential else []

        total_params = 0
        caps_in, caps_out, alphas = [], [], []
        rank_str = ""
        for li in range(num_layers):
            layer = model.model.layers[li]
            mi_l: List[torch.Tensor] = []
            tg_l: List[torch.Tensor] = []
            aa_l: List[torch.Tensor] = []
            nxt_t: List[torch.Tensor] = []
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

            if spec["mode"] == "svdllm":
                wrapper = compress_layer_svdllm_per_expert(layer, mi_l, spec["r_gu"], spec["r_dn"], top_k, device, load_dtype)
                layer.mlp = wrapper
                total_params += wrapper.total_params()
                rank_str = f"gu={spec['r_gu']}/dn={spec['r_dn']}"
            else:
                num_c = int(spec["c"])
                r_in, r_out = choose_cluster_asymmetric_ranks(
                    num_experts, num_c, orig_width, hidden_dim, max_layer_params, out_to_in_ratio=float(spec["ratio"]), step_size=16
                )
                rank_str = f"{r_in}/{r_out}"
                c_gamma = None
                if spec.get("gamma", False):
                    c_gamma = (
                        model.model.layers[li + 1].input_layernorm.weight.detach()
                        if li + 1 < num_layers else model.model.norm.weight.detach()
                    )
                wrapper, ci_f, co_f = compress_layer_cluster_basis(
                    layer, mi_l, tg_l, num_c, r_in, r_out, top_k, spec["mode"], c_gamma,
                    bool(spec.get("alpha", False)), device, load_dtype
                )
                layer.mlp = wrapper
                total_params += wrapper.total_params()
                caps_in.append(ci_f)
                caps_out.append(co_f)
                alphas.append(wrapper.cluster_alphas[0])

            if sequential and li + 1 < num_layers:
                nxt_s: List[torch.Tensor] = []
                with torch.no_grad():
                    for aa_cpu, mi_cpu in zip(aa_l, mi_l):
                        nxt_s.append((aa_cpu.to(device=device, dtype=load_dtype) + layer.mlp(mi_cpu.unsqueeze(0).to(device=device, dtype=load_dtype))[0]).detach().cpu())
                cur_s = nxt_s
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
        mlp_pct = round(100.0 * total_params / max(1, orig_mlp_params), 3)
        entry = {
            "name": spec["name"],
            "ranks": rank_str,
            "mlp_pct_of_orig": mlp_pct,
            "mean_cap_in": round(float(np.mean(caps_in)), 4) if caps_in else None,
            "mean_cap_out": round(float(np.mean(caps_out)), 4) if caps_out else None,
            "mean_alpha": round(float(np.mean(alphas)), 4) if alphas else 1.0,
            "build_sec": build_sec,
            "wt2_1024": wt2_1024,
            **metrics,
        }
        report["results"].append(entry)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        log_message(
            f"  {entry['name']:24s} | r={rank_str:10s} | MLP={mlp_pct:5.2f}% | cap={entry['mean_cap_in']}/{entry['mean_cap_out']} "
            f"| WT2_1024={wt2_1024:6.2f} | WT2_256={entry['wt2_ppl']:6.2f} | domPPL={entry['avg_dom_ppl']:6.2f} "
            f"| KLD={entry['avg_dom_kld']:.4f} | Top1={entry['avg_dom_top1']:5.2f}% | MCQ={entry['avg_mcq']:5.2f}% "
            f"| a={entry['mean_alpha']:.2f} | build={build_sec}s | eval={entry['eval_sec']}s"
        )

    log_message(f"CLUSTER-BASIS SHOOTOUT COMPLETE -> {report_path}")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
