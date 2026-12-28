"""
MAPLE Profiler & Pareto Analyzer for Qwen4-35B-A3B (40 Trunk Layers, 256 Experts/Layer, Top-8 Active).

Features enforced after the 2026-12-22 quality audit:
  1. Hard minimum-calibration adequacy gate (rejects tiny/sparse imatrices before slicing).
  2. Multi-imatrix blending (combine local domain imatrix with dense Unsloth general imatrix).
  3. Explicit score modes: maple, freq, cum_energy, and reap_scale_proxy (router-norm proxy
     when --source-gguf is provided; static GGUF proxy, not runtime forward-hook REAP).
"""

import argparse
import json
import os
import struct
import gguf
import numpy as np


def parse_beta(raw_value: str | float) -> float:
    """Parse energy exponent beta strings ('1/3', '0.5', '1.0') into float."""
    if isinstance(raw_value, (int, float)):
        return float(raw_value)
    normalized = str(raw_value).strip().lower()
    if normalized in ("1/3", "third", "0.333", "0.3333"):
        return 1.0 / 3.0
    if normalized in ("1/2", "0.5", "half"):
        return 0.5
    if normalized in ("1", "1.0", "cum_energy", "sigma"):
        return 1.0
    return float(normalized)


def _read_gguf_router_norms(
    source_gguf_path: str,
    num_layers: int,
    n_experts: int,
) -> tuple[dict[int, np.ndarray], list[str]]:
    """Extract per-expert ||ffn_gate_inp[:, e]||_2 router norms from Qwen4 source GGUF."""
    file_size = os.path.getsize(source_gguf_path)
    with open(source_gguf_path, "rb") as handle:
        header_buffer = handle.read(min(file_size, 64 * 1024 * 1024))
    if header_buffer[:4] != b"GGUF":
        raise ValueError(f"Invalid GGUF magic in {source_gguf_path}")

    offset = 4
    _, tensor_count, kv_count = struct.unpack_from("<IQQ", header_buffer, offset)
    offset += 20
    fixed_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def _read_string(pos: int) -> tuple[str, int]:
        length = struct.unpack_from("<Q", header_buffer, pos)[0]
        pos += 8
        return header_buffer[pos : pos + length].decode("utf-8", errors="replace"), pos + length

    def _skip_value(value_type: int, pos: int) -> int:
        if value_type in fixed_sizes:
            return pos + fixed_sizes[value_type]
        if value_type == 8:
            length = struct.unpack_from("<Q", header_buffer, pos)[0]
            return pos + 8 + length
        if value_type == 9:
            elem_type, count = struct.unpack_from("<IQ", header_buffer, pos)
            pos += 12
            if elem_type in fixed_sizes:
                return pos + fixed_sizes[elem_type] * count
            for _ in range(count):
                pos = _skip_value(elem_type, pos)
            return pos
        raise ValueError(f"Unsupported GGUF value type: {value_type}")

    alignment = 32
    for _ in range(kv_count):
        key, offset = _read_string(offset)
        value_type = struct.unpack_from("<I", header_buffer, offset)[0]
        offset += 4
        if key == "general.alignment" and value_type in (4, 5, 10, 11):
            fmt = {4: "<I", 5: "<i", 10: "<Q", 11: "<q"}[value_type]
            alignment = int(struct.unpack_from(fmt, header_buffer, offset)[0])
            offset += fixed_sizes[value_type]
        else:
            offset = _skip_value(value_type, offset)

    tensor_table: dict[str, tuple[list[int], int, int]] = {}
    for _ in range(tensor_count):
        name, offset = _read_string(offset)
        n_dims = struct.unpack_from("<I", header_buffer, offset)[0]
        offset += 4
        dims = list(struct.unpack_from(f"<{n_dims}Q", header_buffer, offset))
        offset += 8 * n_dims
        tensor_type, rel_offset = struct.unpack_from("<IQ", header_buffer, offset)
        offset += 12
        tensor_table[name] = (dims, int(tensor_type), int(rel_offset))

    data_start = ((offset + alignment - 1) // alignment) * alignment
    factors: dict[int, np.ndarray] = {}
    degraded_signals: list[str] = []

    with open(source_gguf_path, "rb") as handle:
        for layer_index in range(num_layers):
            router_name = f"blk.{layer_index}.ffn_gate_inp.weight"
            layer_factor = np.ones(n_experts, dtype=np.float64)
            if router_name in tensor_table:
                dims, tensor_type, rel_offset = tensor_table[router_name]
                if tensor_type == 0 and len(dims) == 2 and dims[1] == n_experts:
                    hidden_dim = int(dims[0])
                    handle.seek(data_start + rel_offset)
                    router_matrix = np.frombuffer(handle.read(hidden_dim * n_experts * 4), dtype=np.float32)
                    router_matrix = router_matrix.reshape(n_experts, hidden_dim).astype(np.float64)
                    layer_factor = np.maximum(np.linalg.norm(router_matrix, axis=1), 1e-12)
                else:
                    degraded_signals.append(f"{router_name}: unexpected type={tensor_type} dims={dims}")
            else:
                degraded_signals.append(f"{router_name}: missing, defaulted factor=1.0")
            factors[layer_index] = layer_factor
    return factors, degraded_signals


def validate_imatrix_coverage(
    layer_counts: list[np.ndarray],
    imatrix_path: str,
    min_expert_calls: int = 20,
    min_median_calls: int = 200,
    max_sparse_experts: float = 1.0,
    allow_sparse: bool = False,
) -> dict[str, float | int]:
    """Fail fast on under-calibrated imatrices that starve MoE experts."""
    min_calls_per_layer = [float(counts.min()) for counts in layer_counts]
    median_calls_per_layer = [float(np.median(counts)) for counts in layer_counts]
    sparse_counts = [int((counts < min_expert_calls).sum()) for counts in layer_counts]

    stats: dict[str, float | int] = {
        "global_min_calls": int(min(min_calls_per_layer)),
        "median_layer_calls": float(np.median(median_calls_per_layer)),
        "mean_sparse_experts": float(np.mean(sparse_counts)),
        "total_routing_calls": int(sum(float(counts.sum()) for counts in layer_counts)),
    }

    failed_reasons = []
    if stats["global_min_calls"] < max(1, min_expert_calls // 10):
        failed_reasons.append(f"global_min_calls={stats['global_min_calls']} < {max(1, min_expert_calls // 10)}")
    if stats["median_layer_calls"] < min_median_calls:
        failed_reasons.append(f"median_layer_calls={stats['median_layer_calls']:.1f} < {min_median_calls}")
    if stats["mean_sparse_experts"] > max_sparse_experts:
        failed_reasons.append(f"mean_sparse_experts={stats['mean_sparse_experts']:.2f} > {max_sparse_experts}")

    if failed_reasons:
        message = (
            f"Imatrix calibration gate failed for {imatrix_path}: "
            + "; ".join(failed_reasons)
            + ". Use a denser corpus or pass --allow-sparse explicitly for negative-control ablations."
        )
        if allow_sparse:
            print(f"[!] WARNING (allow_sparse=True): {message}")
        else:
            raise ValueError(message)
    return stats


def _load_layer_stats(
    reader: gguf.GGUFReader,
    num_layers: int,
    n_experts: int,
    beta: float = 1.0 / 3.0,
    score_mode: str = "maple",
    proxy_factors: dict[int, np.ndarray] | None = None,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load per-layer counts, mean squared activation sum, and saliency scores."""
    tensor_map = {tensor.name: tensor for tensor in reader.tensors}
    out: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for layer_index in range(num_layers):
        counts_key = f"blk.{layer_index}.ffn_down_exps.weight.counts"
        sum2_key = f"blk.{layer_index}.ffn_down_exps.weight.in_sum2"
        if counts_key not in tensor_map or sum2_key not in tensor_map:
            raise KeyError(f"Missing imatrix tensor for layer {layer_index}: {counts_key} / {sum2_key}")
        counts = np.array(tensor_map[counts_key].data, dtype=np.float64).reshape(n_experts)
        in_sum2 = np.array(tensor_map[sum2_key].data, dtype=np.float64).reshape(n_experts, -1)
        sigma_bar = np.mean(in_sum2, axis=1)
        safe_counts = np.maximum(counts, 1.0)
        mean_energy = np.where(counts > 0, np.maximum(sigma_bar / safe_counts, 0.0), 0.0)

        # Exact formula matches maple_profile_inkling2.compute_layer_scores.
        if score_mode == "freq":
            score = np.where(counts > 0, counts, 0.0)
        elif score_mode == "cum_energy":
            score = np.where(counts > 0, np.maximum(sigma_bar, 0.0), 0.0)
        elif score_mode == "reap_scale_proxy":
            factor = proxy_factors.get(layer_index) if proxy_factors else np.ones(n_experts, dtype=np.float64)
            score = np.where(counts > 0, counts * np.sqrt(mean_energy + 1e-12) * factor, 0.0)
        elif score_mode == "maple":
            if abs(beta - 1.0 / 3.0) < 1e-6:
                score = counts * np.sqrt(np.maximum(sigma_bar, 0.0) + 1e-8)
            elif abs(beta - 1.0) < 1e-6:
                score = np.where(counts > 0, np.maximum(sigma_bar, 0.0), 0.0)
            else:
                score = np.where(counts > 0, counts * (mean_energy ** beta), 0.0)
        else:
            raise ValueError(f"Unsupported score_mode: {score_mode}")

        out[layer_index] = (counts, sigma_bar, score)
    return out


def analyze_pareto(stats_dict: dict, num_layers: int = 40, n_experts: int = 256) -> None:
    """Print expert routing call-coverage curve across retention budgets."""
    candidate_ks = [48, 64, 72, 80, 88, 96, 112, 128, 152, 160, 192]
    print(f"\n=== Qwen4-35B-A3B Expert Routing Pareto Curve ({num_layers} layers x {n_experts} experts) ===")
    print(f"{'k_kept':>6} | {'ret%':>6} | {'Sel_cov%':>10} | {'Freq_cov%':>10} | {'MinLayer_cov%':>13} | {'ActiveCalls_mean':>16}")
    print("-" * 76)
    for k_kept in candidate_ks:
        sel_covs, freq_covs, totals = [], [], []
        for layer_index in range(num_layers):
            counts, _, scores = stats_dict[layer_index]
            total = max(float(counts.sum()), 1.0)
            totals.append(total)
            top_sel = np.argsort(-scores)[:k_kept]
            top_freq = np.argsort(-counts)[:k_kept]
            sel_covs.append(float(counts[top_sel].sum()) / total * 100.0)
            freq_covs.append(float(counts[top_freq].sum()) / total * 100.0)
        print(
            f"{k_kept:6d} | {k_kept/n_experts*100:5.1f}% | {np.mean(sel_covs):9.2f}% | {np.mean(freq_covs):9.2f}% | "
            f"{np.min(sel_covs):12.2f}% | {np.mean(totals):16,.0f}"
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
    score_mode: str = "maple",
    source_gguf: str | None = None,
    allow_sparse: bool = False,
):
    """Build a gated Qwen4 top-k expert selection map with optional multi-imatrix blending."""
    if not (0.0 <= w_primary <= 1.0):
        raise ValueError(f"w_primary must be in [0, 1], got {w_primary}")

    proxy_factors = None
    if score_mode == "reap_scale_proxy":
        if not source_gguf:
            raise ValueError("--source-gguf is required when --score-mode reap_scale_proxy")
        proxy_factors, degraded_signals = _read_gguf_router_norms(source_gguf, num_layers, n_experts)
        if degraded_signals:
            print(f"[!] reap_scale_proxy degraded signals ({len(degraded_signals)}): {degraded_signals[:3]}")

    print(f"[*] Loading primary imatrix: {imatrix_primary} (mode={score_mode}, beta={beta:.4f})")
    reader_1 = gguf.GGUFReader(imatrix_primary, "r")
    stats_1 = _load_layer_stats(reader_1, num_layers, n_experts, beta=beta, score_mode=score_mode, proxy_factors=proxy_factors)
    health_1 = validate_imatrix_coverage(
        [stats_1[layer_index][0] for layer_index in range(num_layers)],
        imatrix_primary,
        allow_sparse=allow_sparse,
    )
    analyze_pareto(stats_1, num_layers, n_experts)

    stats_2 = None
    if imatrix_secondary and w_primary < 1.0:
        print(f"[*] Loading secondary imatrix: {imatrix_secondary} (w_primary={w_primary:.2f})")
        reader_2 = gguf.GGUFReader(imatrix_secondary, "r")
        stats_2 = _load_layer_stats(reader_2, num_layers, n_experts, beta=beta, score_mode=score_mode, proxy_factors=proxy_factors)
        validate_imatrix_coverage(
            [stats_2[layer_index][0] for layer_index in range(num_layers)],
            imatrix_secondary,
            allow_sparse=allow_sparse,
        )

    selection_map: dict[str, list[int]] = {}
    cov1_list, cov2_list, overlap_list = [], [], []
    for layer_index in range(num_layers):
        counts_1, _, scores_1 = stats_1[layer_index]
        norm_1 = scores_1 / max(float(scores_1.sum()), 1e-12)
        if stats_2 is not None:
            counts_2, _, scores_2 = stats_2[layer_index]
            norm_2 = scores_2 / max(float(scores_2.sum()), 1e-12)
            blended = w_primary * norm_1 + (1.0 - w_primary) * norm_2
        else:
            counts_2 = None
            blended = norm_1

        top_selected = sorted(int(idx) for idx in np.argsort(-blended)[:target_k])
        top_freq = sorted(int(idx) for idx in np.argsort(-counts_1)[:target_k])
        selection_map[str(layer_index)] = top_selected

        cov1_list.append(float(counts_1[top_selected].sum()) / max(float(counts_1.sum()), 1.0) * 100.0)
        if counts_2 is not None:
            cov2_list.append(float(counts_2[top_selected].sum()) / max(float(counts_2.sum()), 1.0) * 100.0)
        overlap_list.append(len(set(top_selected) & set(top_freq)))

    out_dir = os.path.dirname(os.path.abspath(output_map_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_map_path, "w", encoding="utf-8") as handle:
        json.dump(selection_map, handle, indent=2)

    msg = (
        f"[+] Saved {target_k}/{n_experts} map ({num_layers} layers, mode={score_mode}) -> {output_map_path} | "
        f"min_calls={health_1['global_min_calls']} med_calls={health_1['median_layer_calls']:.0f} | "
        f"primary_cov={np.mean(cov1_list):.2f}%"
    )
    if cov2_list:
        msg += f" | secondary_cov={np.mean(cov2_list):.2f}%"
    msg += f" | freq_overlap={np.mean(overlap_list):.1f}/{target_k}"
    print(msg)
    return selection_map


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--imatrix", required=True)
    parser.add_argument("--imatrix-secondary", default=None)
    parser.add_argument("--w-primary", type=float, default=1.0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target-experts", type=int, default=96)
    parser.add_argument("--num-layers", type=int, default=40)
    parser.add_argument("--source-experts", type=int, default=256)
    parser.add_argument("--beta", default="1/3", help="Energy exponent beta (e.g. 1/3, 0.5, 1.0)")
    parser.add_argument("--score-mode", default="maple", choices=["maple", "freq", "cum_energy", "reap_scale_proxy"])
    parser.add_argument("--source-gguf", default=None, help="Required for reap_scale_proxy mode")
    parser.add_argument("--allow-sparse", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    beta_val = parse_beta(args.beta)
    if args.analyze_only:
        reader = gguf.GGUFReader(args.imatrix, "r")
        stats = _load_layer_stats(reader, args.num_layers, args.source_experts, beta=beta_val, score_mode=args.score_mode)
        analyze_pareto(stats, args.num_layers, args.source_experts)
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
            score_mode=args.score_mode,
            source_gguf=args.source_gguf,
            allow_sparse=args.allow_sparse,
        )
