"""
MAPLE Profiler & Pareto Analyzer for Qwen4-35B-A3B (40 Trunk Layers, 256 Experts/Layer, Top-8 Active).

Computes composite frequency-energy saliency scores from llama-imatrix GGUF statistics:
  s_{e,l} = C_{e,l} * sqrt(mean_j(Sigma_{e,l,j}) + eps)
Supports blending local broad general-purpose imatrix with Unsloth general imatrix:
  norm(s_local) * w_local + norm(s_unsloth) * (1 - w_local)
Also prints full Pareto call-coverage table across k' in [48, 64, 72, 80, 88, 96, 112, 128, 152, 192]
so expert-retention vs quant-precision tradeoffs are grounded in measured routing statistics.
"""

import argparse
import json
import os
import gguf
import numpy as np


def parse_beta(val: str | float) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    v = str(val).strip().lower()
    if v in ("1/3", "third", "0.333", "0.3333"):
        return 1.0 / 3.0
    if v in ("1/2", "0.5", "half"):
        return 0.5
    if v in ("1", "1.0", "cum_energy", "sigma"):
        return 1.0
    return float(v)


def _load_layer_stats(reader: gguf.GGUFReader, num_layers: int, n_experts: int, beta: float = 1.0 / 3.0):
    tmap = {t.name: t for t in reader.tensors}
    out = {}
    for l in range(num_layers):
        c_key = f"blk.{l}.ffn_down_exps.weight.counts"
        s_key = f"blk.{l}.ffn_down_exps.weight.in_sum2"
        if c_key not in tmap or s_key not in tmap:
            raise KeyError(f"Missing imatrix tensor for layer {l}: {c_key} / {s_key}")
        c = np.array(tmap[c_key].data, dtype=np.float64).reshape(n_experts)
        s2 = np.array(tmap[s_key].data, dtype=np.float64).reshape(n_experts, -1)
        sigma_bar = np.mean(s2, axis=1)
        if abs(beta - 1.0 / 3.0) < 1e-6:
            score = c * np.sqrt(sigma_bar + 1e-8)
        elif abs(beta - 1.0) < 1e-6:
            score = np.where(c > 0, sigma_bar, 0.0)
        else:
            e_bar = np.where(c > 0, sigma_bar / np.maximum(c, 1.0), 0.0)
            score = np.where(c > 0, c * (np.maximum(e_bar, 0.0) ** beta), 0.0)
        out[l] = (c, sigma_bar, score)
    return out


def analyze_pareto(stats_dict: dict, num_layers: int = 40, n_experts: int = 256):
    ks = [48, 64, 72, 80, 88, 96, 112, 128, 152, 192]
    print(f"\n=== Qwen4-35B-A3B Expert Routing Pareto Curve ({num_layers} layers x {n_experts} experts) ===")
    print(f"{'k_kept':>6} | {'ret%':>6} | {'MAPLE_cov%':>10} | {'Freq_cov%':>10} | {'MinLayer_cov%':>13} | {'ActiveCalls_mean':>16}")
    print("-" * 76)
    for k in ks:
        mcovs, fcovs, tots = [], [], []
        for l in range(num_layers):
            c, _, sc = stats_dict[l]
            tot = max(float(c.sum()), 1.0)
            tots.append(tot)
            tm = np.argsort(-sc)[:k]
            tf = np.argsort(-c)[:k]
            mcovs.append(float(c[tm].sum()) / tot * 100.0)
            fcovs.append(float(c[tf].sum()) / tot * 100.0)
        print(
            f"{k:6d} | {k/n_experts*100:5.1f}% | {np.mean(mcovs):9.2f}% | {np.mean(fcovs):9.2f}% | "
            f"{np.min(mcovs):12.2f}% | {np.mean(tots):16,.0f}"
        )


def build_qwen4_map(
    imatrix_primary: str,
    output_map_path: str,
    target_k: int,
    imatrix_secondary: str | None = None,
    w_primary: float = 1.0,
    num_layers: int = 40,
    n_experts: int = 256,
    beta: float = 1.0 / 3.0,
):
    print(f"[*] Loading primary imatrix: {imatrix_primary} (beta={beta:.4f})")
    r1 = gguf.GGUFReader(imatrix_primary, "r")
    s1 = _load_layer_stats(r1, num_layers, n_experts, beta=beta)
    analyze_pareto(s1, num_layers, n_experts)

    s2 = None
    if imatrix_secondary and w_primary < 1.0:
        print(f"[*] Loading secondary imatrix: {imatrix_secondary} (w_primary={w_primary:.2f})")
        r2 = gguf.GGUFReader(imatrix_secondary, "r")
        s2 = _load_layer_stats(r2, num_layers, n_experts, beta=beta)

    selection_map = {}
    cov1_list, cov2_list, ov_list = [], [], []
    for l in range(num_layers):
        c1, _, sc1 = s1[l]
        n1 = sc1 / max(float(sc1.sum()), 1e-12)
        if s2 is not None:
            c2, _, sc2 = s2[l]
            n2 = sc2 / max(float(sc2.sum()), 1e-12)
            sb = w_primary * n1 + (1.0 - w_primary) * n2
        else:
            c2 = None
            sb = n1

        top_maple = sorted([int(x) for x in np.argsort(-sb)[:target_k]])
        top_freq = sorted([int(x) for x in np.argsort(-c1)[:target_k]])
        selection_map[str(l)] = top_maple

        cov1 = float(c1[top_maple].sum()) / max(float(c1.sum()), 1.0) * 100.0
        cov1_list.append(cov1)
        if c2 is not None:
            cov2 = float(c2[top_maple].sum()) / max(float(c2.sum()), 1.0) * 100.0
            cov2_list.append(cov2)
        ov_list.append(len(set(top_maple) & set(top_freq)))

    out_dir = os.path.dirname(os.path.abspath(output_map_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_map_path, "w", encoding="utf-8") as f:
        json.dump(selection_map, f, indent=2)

    msg = f"[+] Saved {target_k}/{n_experts} map ({num_layers} layers) -> {output_map_path} | primary_cov={np.mean(cov1_list):.2f}%"
    if cov2_list:
        msg += f" | secondary_cov={np.mean(cov2_list):.2f}%"
    msg += f" | freq_overlap={np.mean(ov_list):.1f}/{target_k}"
    print(msg)
    return selection_map


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--imatrix", required=True)
    p.add_argument("--imatrix-secondary", default=None)
    p.add_argument("--w-primary", type=float, default=1.0)
    p.add_argument("--output", required=True)
    p.add_argument("--target-experts", type=int, default=96)
    p.add_argument("--num-layers", type=int, default=40)
    p.add_argument("--source-experts", type=int, default=256)
    p.add_argument("--beta", default="1/3", help="Energy exponent beta (e.g. 1/3, 0.5, 1.0)")
    p.add_argument("--analyze-only", action="store_true")
    args = p.parse_args()
    beta_val = parse_beta(args.beta)
    if args.analyze_only:
        r = gguf.GGUFReader(args.imatrix, "r")
        s = _load_layer_stats(r, args.num_layers, args.source_experts, beta=beta_val)
        analyze_pareto(s, args.num_layers, args.source_experts)
    else:
        build_qwen4_map(
            args.imatrix,
            args.output,
            args.target_experts,
            imatrix_secondary=args.imatrix_secondary,
            w_primary=args.w_primary,
            num_layers=args.num_layers,
            n_experts=args.source_experts,
            beta=beta_val,
        )
