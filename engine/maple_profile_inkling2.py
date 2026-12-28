"""
MAPLE Profiler for Inkling-2-Mini (24 Physical Layers, 128 Experts/Layer, Top-8 Active).

Features enforced after the 2026-12-22 quality audit:
  1. Hard minimum-calibration adequacy gate (rejects tiny/sparse imatrices like 12.7 KB work sets).
  2. Multi-imatrix blending (combine broad general imatrix with domain/agent imatrix).
  3. Explicit score modes: maple, freq, cum_energy, and reap_scale_proxy (GGUF-level proxy using
     per-expert ffn_down_exps.scale and router row norm when --source-gguf is supplied).
     Note: reap_scale_proxy is a static GGUF-metadata proxy, NOT exact activation-hook REAP
     (E[g_e * ||W_down(act(x))||]).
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


def _read_gguf_header_offsets(gguf_path: str) -> tuple[int, dict[str, tuple[list[int], int, int]]]:
    """Read GGUF tensor metadata without enumerating newer quant types that old gguf-py rejects."""
    # Step 1: Parse the 64 MiB prefix holding KV metadata and tensor info entries.
    file_size = os.path.getsize(gguf_path)
    with open(gguf_path, "rb") as handle:
        header_buffer = handle.read(min(file_size, 64 * 1024 * 1024))
    if header_buffer[:4] != b"GGUF":
        raise ValueError(f"Invalid GGUF magic in {gguf_path}")

    offset = 4
    _, tensor_count, kv_count = struct.unpack_from("<IQQ", header_buffer, offset)
    offset += 20

    def _read_string(pos: int) -> tuple[str, int]:
        length = struct.unpack_from("<Q", header_buffer, pos)[0]
        pos += 8
        return header_buffer[pos : pos + length].decode("utf-8", errors="replace"), pos + length

    fixed_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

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
    return data_start, tensor_table


def _load_gguf_scale_and_router_norms(
    source_gguf_path: str,
    num_layers: int,
    n_experts: int,
) -> tuple[dict[int, np.ndarray], list[str]]:
    """Extract per-expert |ffn_down_exps.scale| * ||ffn_gate_inp[:, e]||_2 factors."""
    # Step 1: Locate FP32 scale and router tensors from header offsets.
    data_start, tensor_table = _read_gguf_header_offsets(source_gguf_path)
    factors: dict[int, np.ndarray] = {}
    degraded_signals: list[str] = []

    with open(source_gguf_path, "rb") as handle:
        for layer_index in range(num_layers):
            scale_name = f"blk.{layer_index}.ffn_down_exps.scale"
            router_name = f"blk.{layer_index}.ffn_gate_inp.weight"
            layer_factor = np.ones(n_experts, dtype=np.float64)

            if scale_name in tensor_table:
                dims, tensor_type, rel_offset = tensor_table[scale_name]
                if tensor_type == 0 and dims == [n_experts]:
                    handle.seek(data_start + rel_offset)
                    raw_scale = np.frombuffer(handle.read(n_experts * 4), dtype=np.float32)
                    layer_factor *= np.maximum(np.abs(raw_scale.astype(np.float64)), 1e-12)
                else:
                    degraded_signals.append(f"{scale_name}: unexpected type={tensor_type} dims={dims}")
            else:
                degraded_signals.append(f"{scale_name}: missing, defaulted scale=1.0")

            if router_name in tensor_table:
                dims, tensor_type, rel_offset = tensor_table[router_name]
                if tensor_type == 0 and len(dims) == 2 and dims[1] == n_experts:
                    hidden_dim = int(dims[0])
                    handle.seek(data_start + rel_offset)
                    router_matrix = np.frombuffer(handle.read(hidden_dim * n_experts * 4), dtype=np.float32)
                    router_matrix = router_matrix.reshape(n_experts, hidden_dim).astype(np.float64)
                    router_norms = np.linalg.norm(router_matrix, axis=1)
                    layer_factor *= np.maximum(router_norms, 1e-12)
                else:
                    degraded_signals.append(f"{router_name}: unexpected type={tensor_type} dims={dims}")
            else:
                degraded_signals.append(f"{router_name}: missing, defaulted router_norm=1.0")

            factors[layer_index] = layer_factor

    return factors, degraded_signals


def compute_layer_scores(
    counts: np.ndarray,
    sigma_bar: np.ndarray,
    beta: float = 1.0 / 3.0,
    score_mode: str = "maple",
    weight_proxy_factor: np.ndarray | None = None,
) -> np.ndarray:
    """Compute per-expert saliency vector under the requested scoring mode."""
    # Exact formula:
    #   freq:             s[e] = counts[e]
    #   cum_energy:       s[e] = sigma_bar[e] (if counts[e] > 0 else 0)
    #   maple (beta=1/3): s[e] = counts[e] * sqrt(sigma_bar[e] + 1e-8)
    #   maple (general):  s[e] = counts[e] * (sigma_bar[e] / max(counts[e], 1))^beta
    #   reap_scale_proxy: s[e] = counts[e] * sqrt(mean_act_energy[e]) * |down_scale[e]| * ||router_row[e]||_2
    safe_counts = np.maximum(counts, 1.0)
    mean_energy = np.where(counts > 0, np.maximum(sigma_bar / safe_counts, 0.0), 0.0)

    if score_mode == "freq":
        return np.where(counts > 0, counts, 0.0)
    if score_mode == "cum_energy":
        return np.where(counts > 0, np.maximum(sigma_bar, 0.0), 0.0)
    if score_mode == "reap_scale_proxy":
        factor = weight_proxy_factor if weight_proxy_factor is not None else np.ones_like(counts)
        return np.where(counts > 0, counts * np.sqrt(mean_energy + 1e-12) * factor, 0.0)
    if score_mode != "maple":
        raise ValueError(f"Unsupported score_mode: {score_mode}")

    if abs(beta - 1.0 / 3.0) < 1e-6:
        return counts * np.sqrt(np.maximum(sigma_bar, 0.0) + 1e-8)
    if abs(beta - 1.0) < 1e-6:
        return np.where(counts > 0, np.maximum(sigma_bar, 0.0), 0.0)
    return np.where(counts > 0, counts * (mean_energy ** beta), 0.0)


def validate_imatrix_coverage(
    layer_counts: list[np.ndarray],
    imatrix_path: str,
    min_expert_calls: int = 20,
    min_median_calls: int = 200,
    max_sparse_experts: float = 0.5,
    allow_sparse: bool = False,
) -> dict[str, float | int]:
    """Fail fast on under-calibrated imatrices that starve MoE experts."""
    # Step 1: Aggregate routing-call quantiles and sparse-expert counts across all layers.
    min_calls_per_layer = [float(counts.min()) for counts in layer_counts]
    median_calls_per_layer = [float(np.median(counts)) for counts in layer_counts]
    sparse_counts = [int((counts < min_expert_calls).sum()) for counts in layer_counts]

    stats: dict[str, float | int] = {
        "global_min_calls": int(min(min_calls_per_layer)),
        "median_layer_calls": float(np.median(median_calls_per_layer)),
        "mean_sparse_experts": float(np.mean(sparse_counts)),
        "total_routing_calls": int(sum(float(counts.sum()) for counts in layer_counts)),
    }

    # Step 2: Refuse sparse calibration unless explicitly overridden for ablation tests.
    failed_reasons = []
    if stats["global_min_calls"] < max(1, min_expert_calls // 4):
        failed_reasons.append(f"global_min_calls={stats['global_min_calls']} < {max(1, min_expert_calls // 4)}")
    if stats["median_layer_calls"] < min_median_calls:
        failed_reasons.append(f"median_layer_calls={stats['median_layer_calls']:.1f} < {min_median_calls}")
    if stats["mean_sparse_experts"] > max_sparse_experts:
        failed_reasons.append(f"mean_sparse_experts={stats['mean_sparse_experts']:.2f} > {max_sparse_experts}")

    if failed_reasons:
        message = (
            f"Imatrix calibration gate failed for {imatrix_path}: "
            + "; ".join(failed_reasons)
            + ". Use a dense general imatrix (e.g. >= 500k tokens / Unsloth 8k-chunk imatrix) "
            "or pass --allow-sparse explicitly for negative-control ablations."
        )
        if allow_sparse:
            print(f"[!] WARNING (allow_sparse=True): {message}")
        else:
            raise ValueError(message)

    return stats


def _load_inkling_imatrix_stats(
    imatrix_path: str,
    num_layers: int,
    n_experts: int,
    beta: float,
    score_mode: str,
    proxy_factors: dict[int, np.ndarray] | None,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], list[np.ndarray]]:
    """Read counts, sigma_bar, and saliency scores for every layer."""
    reader = gguf.GGUFReader(imatrix_path, "r")
    tensor_map = {tensor.name: tensor for tensor in reader.tensors}
    layer_stats: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    all_counts: list[np.ndarray] = []

    for layer_index in range(num_layers):
        counts_key = f"blk.{layer_index}.ffn_down_exps.weight.counts"
        sum2_key = f"blk.{layer_index}.ffn_down_exps.weight.in_sum2"
        if counts_key not in tensor_map or sum2_key not in tensor_map:
            raise KeyError(f"Missing expected imatrix keys for layer {layer_index}: {counts_key}, {sum2_key}")

        counts = np.array(tensor_map[counts_key].data, dtype=np.float64).reshape(n_experts)
        in_sum2 = np.array(tensor_map[sum2_key].data, dtype=np.float64).reshape(n_experts, -1)
        sigma_bar = np.mean(in_sum2, axis=1)
        layer_factor = proxy_factors.get(layer_index) if proxy_factors else None
        scores = compute_layer_scores(counts, sigma_bar, beta=beta, score_mode=score_mode, weight_proxy_factor=layer_factor)
        layer_stats[layer_index] = (counts, scores)
        all_counts.append(counts)

    return layer_stats, all_counts


def profile_inkling2(
    imatrix_path: str,
    output_map_path: str,
    target_k: int = 56,
    num_layers: int = 24,
    n_experts: int = 128,
    beta: float = 1.0 / 3.0,
    imatrix_secondary: str | None = None,
    w_primary: float = 1.0,
    score_mode: str = "maple",
    source_gguf: str | None = None,
    allow_sparse: bool = False,
):
    """Build a per-layer top-k expert retention map with calibration gating and optional blending."""
    if not (0.0 <= w_primary <= 1.0):
        raise ValueError(f"w_primary must be in [0, 1], got {w_primary}")

    # Step 1: Load optional GGUF down-scale and router-norm proxy factors for reap_scale_proxy.
    proxy_factors = None
    degraded_signals: list[str] = []
    if score_mode == "reap_scale_proxy":
        if not source_gguf:
            raise ValueError("--source-gguf is required when --score-mode reap_scale_proxy")
        proxy_factors, degraded_signals = _load_gguf_scale_and_router_norms(source_gguf, num_layers, n_experts)
        if degraded_signals:
            print(f"[!] reap_scale_proxy degraded signals ({len(degraded_signals)}): {degraded_signals[:3]}")

    # Step 2: Load and gate primary (and optional secondary) imatrices.
    print(f"[*] Loading primary imatrix from {imatrix_path} (mode={score_mode}, beta={beta:.4f})...")
    primary_stats, primary_counts = _load_inkling_imatrix_stats(
        imatrix_path, num_layers, n_experts, beta, score_mode, proxy_factors
    )
    primary_health = validate_imatrix_coverage(primary_counts, imatrix_path, allow_sparse=allow_sparse)

    secondary_stats = None
    if imatrix_secondary and w_primary < 1.0:
        print(f"[*] Loading secondary imatrix from {imatrix_secondary} (w_primary={w_primary:.2f})...")
        secondary_stats, secondary_counts = _load_inkling_imatrix_stats(
            imatrix_secondary, num_layers, n_experts, beta, score_mode, proxy_factors
        )
        validate_imatrix_coverage(secondary_counts, imatrix_secondary, allow_sparse=allow_sparse)

    # Step 3: Blend normalized saliency scores and select top-k experts per layer.
    selection_map: dict[str, list[int]] = {}
    primary_coverages = []
    secondary_coverages = []
    freq_coverages = []
    overlaps = []

    for layer_index in range(num_layers):
        counts_1, scores_1 = primary_stats[layer_index]
        norm_1 = scores_1 / max(float(scores_1.sum()), 1e-12)
        if secondary_stats is not None:
            counts_2, scores_2 = secondary_stats[layer_index]
            norm_2 = scores_2 / max(float(scores_2.sum()), 1e-12)
            # Exact formula: blended_score = w_primary * norm_1 + (1 - w_primary) * norm_2
            combined_scores = w_primary * norm_1 + (1.0 - w_primary) * norm_2
        else:
            counts_2 = None
            combined_scores = norm_1

        top_selected = sorted(int(idx) for idx in np.argsort(-combined_scores)[:target_k])
        top_freq = sorted(int(idx) for idx in np.argsort(-counts_1)[:target_k])
        selection_map[str(layer_index)] = top_selected

        total_1 = max(float(counts_1.sum()), 1.0)
        cov_1 = float(counts_1[top_selected].sum()) / total_1 * 100.0
        cov_freq = float(counts_1[top_freq].sum()) / total_1 * 100.0
        overlap = len(set(top_selected) & set(top_freq))

        primary_coverages.append(cov_1)
        freq_coverages.append(cov_freq)
        overlaps.append(overlap)
        if counts_2 is not None:
            cov_2 = float(counts_2[top_selected].sum()) / max(float(counts_2.sum()), 1.0) * 100.0
            secondary_coverages.append(cov_2)

        if layer_index in (0, 6, 12, 17, 18, 23):
            extra = f" | Sec cov={secondary_coverages[-1]:.2f}%" if counts_2 is not None else ""
            print(
                f"  Layer {layer_index:02d}: calls={int(total_1):,} | Sel cov={cov_1:.2f}% | "
                f"Freq cov={cov_freq:.2f}%{extra} | freq_overlap={overlap}/{target_k}"
            )

    out_dir = os.path.dirname(os.path.abspath(output_map_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_map_path, "w", encoding="utf-8") as handle:
        json.dump(selection_map, handle, indent=2)

    summary = (
        f"[+] Saved {target_k}-expert map ({num_layers} layers, mode={score_mode}) -> {output_map_path}\n"
        f"    Health: min_calls={primary_health['global_min_calls']} | "
        f"med_calls={primary_health['median_layer_calls']:.0f} | sparse={primary_health['mean_sparse_experts']:.2f}/{n_experts}\n"
        f"    Mean call coverage: Primary={np.mean(primary_coverages):.2f}% vs Freq={np.mean(freq_coverages):.2f}%"
    )
    if secondary_coverages:
        summary += f" | Secondary={np.mean(secondary_coverages):.2f}%"
    summary += f" | Mean freq_overlap={np.mean(overlaps):.2f}/{target_k}"
    print(summary)
    return selection_map


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--imatrix", required=True)
    parser.add_argument("--imatrix-secondary", default=None)
    parser.add_argument("--w-primary", type=float, default=1.0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target-experts", type=int, default=56)
    parser.add_argument("--num-layers", type=int, default=24)
    parser.add_argument("--source-experts", type=int, default=128)
    parser.add_argument("--beta", default="1/3", help="Energy exponent beta (e.g. 1/3, 0.5, 1.0)")
    parser.add_argument("--score-mode", default="maple", choices=["maple", "freq", "cum_energy", "reap_scale_proxy"])
    parser.add_argument("--source-gguf", default=None, help="Required for reap_scale_proxy mode")
    parser.add_argument("--allow-sparse", action="store_true", help="Allow under-calibrated imatrix for negative controls")
    args = parser.parse_args()
    profile_inkling2(
        args.imatrix,
        args.output,
        args.target_experts,
        args.num_layers,
        args.source_experts,
        parse_beta(args.beta),
        imatrix_secondary=args.imatrix_secondary,
        w_primary=args.w_primary,
        score_mode=args.score_mode,
        source_gguf=args.source_gguf,
        allow_sparse=args.allow_sparse,
    )
