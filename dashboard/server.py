"""Lightweight live HTTP server for the MAPLE MoE Pruning & Quantization Lab Dashboard.

Reads real verified artifacts directly from `E:\\maple\\logs\\` (JSON reports, `exact_stats.npz`,
`curves_dense.npz`, `curves_mixed.npz`, `flexnm_v2_cuda_bench.json`, and latest Colab run log)
and serves a zero-dependency single-page scientific telemetry UI on `http://127.0.0.1:8765`.
"""

from __future__ import annotations

import argparse
import http.server
import json
import math
import re
import socketserver
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
LOGS_ROOT = REPO_ROOT / "logs"
DASH_DIR = Path(__file__).resolve().parent
DEFAULT_COLAB_LOG_DIR = Path(
    r"C:\Users\amans\.gemini\antigravity\brain\f69fd820-9ba5-4334-a46d-8679910473a6\scratch"
)
DEFAULT_COLAB_LOG = DEFAULT_COLAB_LOG_DIR / "maple_10x_v4.log"


def _resolve_latest_colab_log(configured_path: Path) -> Path:
    """Return newest `maple_10x_v*.log` in configured directory (or fallback to exact path)."""
    parent = configured_path.parent
    if not parent.exists():
        return configured_path
    candidates = sorted(
        parent.glob("maple_10x_v*.log"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else configured_path

_CACHE_LOCK = threading.Lock()
_NPZ_CACHE: Dict[str, Any] = {}


def _safe_num(val: Any) -> Optional[float]:
    """Convert numeric value to finite Python float or None."""
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return round(num, 4) if math.isfinite(num) else None


def _load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    """Read JSON safely returning None on missing or partially written files."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def _classify_family(name: str, kind: str) -> str:
    """Assign each verified run to a clear visual family tag for charts and filters."""
    low = name.lower()
    if "fp8" in low:
        return "fp8_ref"
    if "spqr" in low:
        return "maple_spqr"
    if "flexbit" in low or "spq_" in low:
        return "maple_flexbit"
    if "smooth_fwht" in low:
        return "maple_smooth_gptq"
    if "gptq" in low or "awq" in low or "int8" in low:
        return "gptq_awq"
    if "blockobs" in low or "flexnm_plus" in low:
        return "maple_blockobs"
    if "flexnm" in low or "7_16" in low or "3_8" in low:
        return "maple_flexnm"
    if "24h" in low or "2_4" in low or "wanda_24" in low:
        return "sparse_24"
    if "dpma" in low:
        return "competitor"
    if kind in ("dense", "ean", "hope", "fn_prune", "msmoe", "hcsmoe", "diep"):
        return "whole_expert"
    return "whole_expert"


def _load_exact_network_stats() -> Dict[str, Any]:
    """Load real 16x64 OLMoE expert routing counts, gate sums, REAP mass, and twin cosines."""
    cache_key = "network_stats"
    with _CACHE_LOCK:
        if cache_key in _NPZ_CACHE:
            return _NPZ_CACHE[cache_key]

    stats_path = LOGS_ROOT / "olmoe_shootout_v3" / "exact_stats.npz"
    dense_curves_path = LOGS_ROOT / "olmoe_10x" / "curves_dense.npz"
    mixed_curves_path = LOGS_ROOT / "olmoe_10x" / "curves_mixed.npz"

    layers_out: List[Dict[str, Any]] = []
    all_counts: List[float] = []
    all_reap: List[float] = []
    global_dense_curves: Optional[np.ndarray] = None
    global_mixed_curves: Optional[np.ndarray] = None

    if dense_curves_path.exists():
        global_dense_curves = np.load(dense_curves_path)["curves"].astype(np.float64)
    if mixed_curves_path.exists():
        global_mixed_curves = np.load(mixed_curves_path)["curves"].astype(np.float64)

    if stats_path.exists():
        raw = np.load(stats_path)
        layer_indices = [int(x) for x in raw["layer_indices"]]
        for li in layer_indices:
            prefix = f"L{li}"
            gram = raw[f"{prefix}_gram"][0].astype(np.float64)
            counts = raw[f"{prefix}_counts"][0].astype(np.float64)
            gate_sum = raw[f"{prefix}_gate_sum"][0].astype(np.float64)
            reap_mass = raw[f"{prefix}_reap_mass"][0].astype(np.float64)
            energy = float(raw[f"{prefix}_target_energy"][0])
            num_exp = int(counts.shape[0])

            # Step 1: Compute pairwise cosine matrix in output-Gram space to surface real twins.
            diag = np.sqrt(np.maximum(np.diag(gram), 1e-18))
            cos_mat = np.clip(gram / (diag[:, None] * diag[None, :]), -1.0, 1.0)
            np.fill_diagonal(cos_mat, -2.0)

            experts_list: List[Dict[str, Any]] = []
            max_count = max(float(counts.max()), 1.0)
            max_reap = max(float(reap_mass.max()), 1e-9)

            for eid in range(num_exp):
                top_twin_idx = np.argsort(-cos_mat[eid])[:3]
                twins = [
                    {"e": int(tw), "cos": round(float(cos_mat[eid, tw]), 3)}
                    for tw in top_twin_idx
                    if cos_mat[eid, tw] > -1.0
                ]
                g_idx = li * num_exp + eid
                dense_c = (
                    [round(float(v), 5) for v in global_dense_curves[g_idx]]
                    if global_dense_curves is not None and g_idx < global_dense_curves.shape[0]
                    else []
                )
                mixed_c = (
                    [round(float(v), 5) for v in global_mixed_curves[g_idx]]
                    if global_mixed_curves is not None and g_idx < global_mixed_curves.shape[0]
                    else []
                )
                experts_list.append(
                    {
                        "e": eid,
                        "cnt": round(float(counts[eid]), 1),
                        "cnt_norm": round(float(counts[eid] / max_count), 4),
                        "gate": round(float(gate_sum[eid] / max(counts[eid], 1.0)), 4),
                        "reap": round(float(reap_mass[eid]), 2),
                        "reap_norm": round(float(reap_mass[eid] / max_reap), 4),
                        "diag_e": round(float(gram[eid, eid]), 3),
                        "twins": twins,
                        "dc": dense_c,
                        "mc": mixed_c,
                    }
                )
                all_counts.append(float(counts[eid]))
                all_reap.append(float(reap_mass[eid]))

            # Real non-flat layer metrics from curves_dense.npz:
            # 1) peak_share: max single-expert fraction of layer INT2 error (reveals super-hubs L01-L03, L08-L09!)
            # 2) int3_ratio: sum(INT3) / sum(INT2) relative residual tail.
            if global_dense_curves is not None:
                layer_slice = global_dense_curves[li * num_exp : (li + 1) * num_exp]
                layer_sens = round(float(layer_slice[:, 0].max()) * 100.0, 2)
                int3_tail = round(float(layer_slice[:, 1].sum()) * 100.0, 2)
            else:
                layer_sens = round(energy, 2)
                int3_tail = 0.0
            layers_out.append(
                {
                    "l": li,
                    "energy": round(energy, 2),
                    "sensitivity": layer_sens,
                    "int3_tail": int3_tail,
                    "experts": experts_list,
                }
            )

    # Compute real 1024-expert Lorenz curves, Gini indices, and routing histogram bins.
    def _lorenz_and_gini(values: List[float], steps: int = 32) -> Tuple[List[List[float]], float]:
        if not values:
            return [], 0.0
        arr = np.sort(np.maximum(np.asarray(values, dtype=np.float64), 0.0))
        total = float(arr.sum())
        if total <= 1e-12:
            return [[0.0, 0.0], [1.0, 1.0]], 0.0
        cum = np.concatenate(([0.0], np.cumsum(arr) / total))
        n_items = len(arr)
        idx = np.linspace(0, n_items, steps + 1).astype(int)
        curve = [[round(float(i / n_items), 4), round(float(cum[i]), 4)] for i in idx]
        area = float(np.trapezoid(cum, dx=1.0 / n_items)) if hasattr(np, "trapezoid") else float(np.trapz(cum, dx=1.0 / n_items))
        return curve, round(max(0.0, min(1.0, 1.0 - 2.0 * area)), 3)

    lorenz_cnt, gini_cnt = _lorenz_and_gini(all_counts)
    lorenz_reap, gini_reap = _lorenz_and_gini(all_reap)
    hist_counts: List[Dict[str, Any]] = []
    if all_counts:
        cnt_arr = np.asarray(all_counts, dtype=np.float64)
        bin_edges = np.linspace(0.0, float(cnt_arr.max()), 15)
        freqs, _ = np.histogram(cnt_arr, bins=bin_edges)
        for bi in range(len(freqs)):
            hist_counts.append(
                {
                    "lo": int(round(bin_edges[bi])),
                    "hi": int(round(bin_edges[bi + 1])),
                    "n": int(freqs[bi]),
                }
            )

    payload = {
        "num_layers": len(layers_out),
        "num_experts": 64 if not layers_out else len(layers_out[0]["experts"]),
        "has_dense_curves": global_dense_curves is not None,
        "has_mixed_curves": global_mixed_curves is not None,
        "dense_curve_labels": ["INT2", "INT3", "INT4", "FP8", "FP16"],
        "mixed_curve_labels": ["Drop", "4:16+I4", "7:16+I4", "I3", "I4", "FP8"],
        "lorenz": {
            "counts": lorenz_cnt,
            "gini_counts": gini_cnt,
            "reap": lorenz_reap,
            "gini_reap": gini_reap,
        },
        "hist_counts": hist_counts,
        "layers": layers_out,
    }
    with _CACHE_LOCK:
        _NPZ_CACHE[cache_key] = payload
    return payload


def _load_gram_matrix(layer_idx: int) -> Dict[str, Any]:
    """Return cached 64x64 cosine similarity matrix for one OLMoE layer from exact_stats.npz."""
    safe_idx = max(0, min(15, int(layer_idx)))
    cache_key = f"gram_L{safe_idx}"
    with _CACHE_LOCK:
        if cache_key in _NPZ_CACHE:
            return _NPZ_CACHE[cache_key]

    stats_path = LOGS_ROOT / "olmoe_shootout_v3" / "exact_stats.npz"
    if not stats_path.exists():
        return {"layer": safe_idx, "size": 0, "matrix": []}

    raw = np.load(stats_path)
    key = f"L{safe_idx}_gram"
    if key not in raw:
        return {"layer": safe_idx, "size": 0, "matrix": []}
    gram = raw[key][0].astype(np.float64)
    diag = np.sqrt(np.maximum(np.diag(gram), 1e-18))
    cos_mat = np.clip(gram / (diag[:, None] * diag[None, :]), -1.0, 1.0)
    np.fill_diagonal(cos_mat, 1.0)
    off = cos_mat[np.triu_indices(cos_mat.shape[0], k=1)]
    tri_r, tri_c = np.triu_indices(cos_mat.shape[0], k=1)
    top_idx = np.argsort(-off)[:8]
    top_pairs = [
        {"a": int(tri_r[idx]), "b": int(tri_c[idx]), "cos": round(float(off[idx]), 3)}
        for idx in top_idx
    ]
    out = {
        "layer": safe_idx,
        "size": int(cos_mat.shape[0]),
        "max_offdiag": round(float(off.max()), 3),
        "mean_offdiag": round(float(off.mean()), 3),
        "top_pairs": top_pairs,
        "matrix": [[round(float(v), 2) for v in row] for row in cos_mat],
    }
    with _CACHE_LOCK:
        _NPZ_CACHE[cache_key] = out
    return out


def _parse_colab_log(log_path: Path) -> Dict[str, Any]:
    """Extract live progress, active model, active layer, warnings, and clean tail lines."""
    if not log_path.exists():
        return {"found": False, "active_model": "idle", "layer_done": 0, "layer_total": 16, "tail": []}

    raw_text = log_path.read_text(encoding="utf-8", errors="ignore")
    # Remove carriage-return tqdm progress clutter so tail stays crisp.
    clean_lines: List[str] = []
    for line in raw_text.splitlines():
        if "\r" in line:
            line = line.split("\r")[-1]
        stripped = line.strip()
        if not stripped:
            continue
        if "Loading weights:" in stripped and "100%" not in stripped:
            continue
        clean_lines.append(stripped)

    active_model = "idle"
    layer_done = 0
    layer_total = 16
    stage = "running"
    oom_warnings = 0
    completed_lines = 0
    last_ts = ""
    layer_events: List[Dict[str, Any]] = []
    last_layer_elapsed = 0.0

    layer_re = re.compile(r"\[([a-zA-Z0-9_]+)\]\s+L(\d+)/(\d+)\s+done\s+\(([\d.]+)s elapsed\)")
    done_re = re.compile(r"\[\d{2}:\d{2}:\d{2}\s+UTC\]\s+([a-zA-Z0-9_]+)\s+\|\s+bpw=")
    ts_re = re.compile(r"\[(\d{2}:\d{2}:\d{2}\s+UTC)\]")

    for line in clean_lines:
        ts_m = ts_re.search(line)
        cur_ts = ts_m.group(1) if ts_m else last_ts
        if ts_m:
            last_ts = cur_ts
        if "memory mapping failed with OOM" in line:
            oom_warnings += 1
        lay_m = layer_re.search(line)
        if lay_m:
            active_model = lay_m.group(1)
            layer_done = int(lay_m.group(2)) + 1
            layer_total = int(lay_m.group(3)) + 1
            last_layer_elapsed = float(lay_m.group(4))
            stage = "building" if layer_done < layer_total else "evaluating"
            layer_events.append(
                {
                    "model": active_model,
                    "layer": layer_done,
                    "elapsed_s": round(last_layer_elapsed, 1),
                    "utc": cur_ts,
                }
            )
        d_m = done_re.search(line)
        if d_m:
            completed_lines += 1
            if d_m.group(1) == active_model:
                stage = "next_model"

    mtime_val = log_path.stat().st_mtime
    sec_per_layer = round(last_layer_elapsed / max(layer_done, 1), 1) if layer_done > 0 else 0.0
    return {
        "found": True,
        "log_file": log_path.name,
        "mtime_epoch": round(mtime_val, 1),
        "log_age_sec": round(max(0.0, time.time() - mtime_val), 1),
        "last_utc": last_ts,
        "active_model": active_model,
        "stage": stage,
        "layer_done": layer_done,
        "layer_total": layer_total,
        "elapsed_s": round(last_layer_elapsed, 1),
        "sec_per_layer": sec_per_layer,
        "layer_events": layer_events[-18:],
        "oom_warnings": oom_warnings,
        "completed_in_log": completed_lines,
        "tail": clean_lines[-18:],
    }


def _collect_all_runs() -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Merge verified OLMoE benchmark rows across all log JSONs (newest harness wins duplicates)."""
    sources = [
        ("maple_24h", LOGS_ROOT / "olmoe_24h" / "maple_24h_report.json", "2:4 + Prune"),
        ("flexnm_v1", LOGS_ROOT / "olmoe_flexnm" / "flexnm_report.json", "Packed 7:16 (v1)"),
        ("reasoning_gate", LOGS_ROOT / "olmoe_all_ratios" / "all_ratios_reasoning_gate.json", "Reasoning Gate"),
        ("10x_8bpw", LOGS_ROOT / "olmoe_10x" / "maple_10x_8bpw.json", "Sim FP8 Ref"),
        ("10x_4bpw", LOGS_ROOT / "olmoe_10x" / "maple_10x_4bpw.json", "Sim 4-bit"),
        ("10x_2_3bpw", LOGS_ROOT / "olmoe_10x" / "maple_10x_2_3bpw.json", "Sim 2-3 bit"),
        ("10x_vq", LOGS_ROOT / "olmoe_10x" / "maple_10x_vq.json", "Sim VQ / Safe-Flex"),
        ("10x_flexvq", LOGS_ROOT / "olmoe_10x" / "maple_10x_flexvq.json", "Sim FlexVQ Hybrid"),
        ("all_ratios_dense", LOGS_ROOT / "olmoe_all_ratios" / "all_ratios_dense.json", "Dense Competitors"),
        ("all_ratios_elastic", LOGS_ROOT / "olmoe_all_ratios" / "all_ratios_elastic_fp16.json", "Elastic FP16"),
    ]

    baseline: Dict[str, Any] = {
        "name": "unpruned_64e_fp16",
        "bpw_total": 16.0,
        "mlp_pct_fp16": 100.0,
        "wt2_1024": 11.4821,
        "wt2_ppl": 17.1797,
        "avg_dom_ppl": 9.6393,
        "avg_dom_kld": 0.0,
        "avg_dom_top1": 100.0,
        "avg_mcq": 61.89,
        "piqa_pct": 77.33,
        "mmlu_pct": 56.14,
        "gsm8k_pct": 60.0,
        "gsm8k_loop_pct": 2.5,
        "humaneval_pct": 56.67,
        "prompt_loop_pct": 0.0,
    }

    runs_by_name: Dict[str, Dict[str, Any]] = {}

    for src_id, path, note in sources:
        blob = _load_json_if_exists(path)
        if not blob:
            continue
        base_obj = blob.get("baseline")
        if isinstance(base_obj, dict):
            b_dom = base_obj.get("domains") or {}
            b_mcq = base_obj.get("mcq") or {}
            if b_mcq and not baseline.get("mcq"):
                baseline["mcq"] = {str(k): _safe_num(v) for k, v in b_mcq.items()}
            if b_dom and not baseline.get("code_ppl"):
                baseline.update(
                    {
                        "code_ppl": _safe_num((b_dom.get("code") or {}).get("ppl")),
                        "math_ppl": _safe_num((b_dom.get("math") or {}).get("ppl")),
                        "prose_ppl": _safe_num((b_dom.get("prose") or {}).get("ppl")),
                        "code_kld": 0.0,
                        "math_kld": 0.0,
                        "prose_kld": 0.0,
                        "code_top1": 100.0,
                        "math_top1": 100.0,
                        "prose_top1": 100.0,
                    }
                )
            if base_obj.get("extended"):
                ext = base_obj["extended"]
                baseline.update(
                    {
                        "wt2_1024": _safe_num(base_obj.get("wt2_1024")) or baseline["wt2_1024"],
                        "avg_dom_ppl": _safe_num(base_obj.get("avg_dom_ppl")) or baseline["avg_dom_ppl"],
                        "avg_mcq": _safe_num(base_obj.get("avg_mcq")) or baseline["avg_mcq"],
                        "piqa_pct": _safe_num(ext.get("piqa_pct")),
                        "mmlu_pct": _safe_num(ext.get("mmlu_pct")),
                        "gsm8k_pct": _safe_num(ext.get("gsm8k_pct")),
                        "gsm8k_loop_pct": _safe_num(ext.get("gsm8k_loop_pct")),
                        "humaneval_pct": _safe_num(ext.get("humaneval_pct")),
                        "prompt_loop_pct": _safe_num(ext.get("prompt_loop_pct")),
                    }
                )
        for row in blob.get("results", []):
            name = str(row.get("name", "unknown"))
            kind = str(row.get("kind", "unknown"))
            ext = row.get("extended") or {}
            # Compute honest bpw_total if legacy report only recorded total_fp16_bytes_pct.
            pct_fp16 = row.get("mlp_pct_fp16")
            if pct_fp16 is None:
                pct_fp16 = row.get("total_fp16_bytes_pct")
            bpw = row.get("bpw_total")
            if bpw is None and pct_fp16 is not None:
                bpw = 16.0 * (float(pct_fp16) / 100.0)
            if pct_fp16 is None and bpw is not None:
                pct_fp16 = 100.0 * (float(bpw) / 16.0)

            kld_val = _safe_num(row.get("avg_dom_kld"))
            top1_val = _safe_num(row.get("avg_dom_top1"))
            # Fix legacy Stage-1 rows where teacher_dom_lp=None produced fake KLD=0.0 / Top1=100.0.
            if kld_val == 0.0 and top1_val == 100.0 and name != "unpruned_64e_fp16":
                kld_val = None
                top1_val = None

            doms = row.get("domains") or {}
            mcq_raw = row.get("mcq") or {}
            no_kld = kld_val is None
            runs_by_name[name] = {
                "name": name,
                "source": src_id,
                "badge": note,
                "family": _classify_family(name, kind),
                "kind": kind,
                "bpw_total": _safe_num(bpw),
                "mlp_pct_fp16": _safe_num(pct_fp16),
                "kept_expert_pct": _safe_num(row.get("kept_expert_pct"))
                if row.get("kept_expert_pct") is not None
                else (87.5 if "56e" in name else (50.0 if "32e" in name else 100.0)),
                "avg_nnz_pct": _safe_num(row.get("avg_nnz_pct"))
                if row.get("avg_nnz_pct") is not None
                else _safe_num(row.get("nnz_pct_of_orig")),
                "wt2_1024": _safe_num(row.get("wt2_1024")),
                "wt2_256": _safe_num(row.get("wt2_ppl")),
                "avg_dom_ppl": _safe_num(row.get("avg_dom_ppl")),
                "code_ppl": _safe_num((doms.get("code") or {}).get("ppl")),
                "math_ppl": _safe_num((doms.get("math") or {}).get("ppl")),
                "prose_ppl": _safe_num((doms.get("prose") or {}).get("ppl")),
                "code_kld": None if no_kld else _safe_num((doms.get("code") or {}).get("kld")),
                "math_kld": None if no_kld else _safe_num((doms.get("math") or {}).get("kld")),
                "prose_kld": None if no_kld else _safe_num((doms.get("prose") or {}).get("kld")),
                "code_top1": None if no_kld else _safe_num((doms.get("code") or {}).get("top1_pct")),
                "math_top1": None if no_kld else _safe_num((doms.get("math") or {}).get("top1_pct")),
                "prose_top1": None if no_kld else _safe_num((doms.get("prose") or {}).get("top1_pct")),
                "kld": kld_val,
                "top1_pct": top1_val,
                "mcq": {str(k): _safe_num(v) for k, v in mcq_raw.items()},
                "avg_mcq": _safe_num(row.get("avg_mcq")),
                "piqa_pct": _safe_num(ext.get("piqa_pct")),
                "mmlu_pct": _safe_num(ext.get("mmlu_pct")),
                "gsm8k_pct": _safe_num(ext.get("gsm8k_pct")),
                "gsm8k_loop_pct": _safe_num(ext.get("gsm8k_loop_pct")),
                "humaneval_pct": _safe_num(ext.get("humaneval_pct")),
                "prompt_loop_pct": _safe_num(ext.get("prompt_loop_pct")),
                "build_sec": _safe_num(row.get("build_sec")),
                "eval_sec": _safe_num(row.get("eval_sec")),
                "gradient_steps": int(row.get("gradient_steps", 0) or 0),
                "simulated": src_id.startswith("10x_"),
                "alloc_summary": row.get("alloc_summary") or {},
            }

    runs_list = sorted(
        runs_by_name.values(),
        key=lambda item: (item["wt2_1024"] if item["wt2_1024"] is not None else 9999.0),
    )
    return baseline, runs_list


def build_state_payload(colab_log_path: Path) -> Dict[str, Any]:
    """Assemble full real-time telemetry state JSON."""
    baseline, runs = _collect_all_runs()
    kernel_bench = _load_json_if_exists(LOGS_ROOT / "olmoe_all_ratios" / "flexnm_v2_cuda_bench.json") or {}
    vq_kernel_bench = _load_json_if_exists(LOGS_ROOT / "olmoe_10x" / "vq4d_256_cuda_bench.json") or {}
    active_log = _resolve_latest_colab_log(colab_log_path) if colab_log_path == DEFAULT_COLAB_LOG else colab_log_path
    return {
        "server_time_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "model_id": "allenai/OLMoE-1B-7B-0125-Instruct",
        "baseline": baseline,
        "runs": runs,
        "kernel_bench": kernel_bench,
        "vq_kernel_bench": vq_kernel_bench,
        "live_log": _parse_colab_log(active_log),
        "network": _load_exact_network_stats(),
    }


def make_handler(colab_log_path: Path) -> type[http.server.BaseHTTPRequestHandler]:
    """Bind request handler class with configured Colab log path."""

    class MapleDashHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            clean_path = self.path.split("?")[0]
            if clean_path in ("/", "/index.html"):
                html = (DASH_DIR / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if clean_path == "/api/state":
                body = json.dumps(build_state_payload(colab_log_path)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if clean_path == "/api/gram":
                layer_q = 0
                if "?" in self.path:
                    m = re.search(r"layer=(\d+)", self.path)
                    if m:
                        layer_q = int(m.group(1))
                body = json.dumps(_load_gram_matrix(layer_q)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "public, max-age=60")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if clean_path == "/health":
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(404)

    return MapleDashHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="MAPLE live telemetry dashboard server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--colab-log", default=str(DEFAULT_COLAB_LOG))
    args = parser.parse_args()

    socketserver.TCPServer.allow_reuse_address = True
    handler = make_handler(Path(args.colab_log))
    with socketserver.ThreadingTCPServer((args.host, args.port), handler) as httpd:
        print(f"MAPLE Dashboard listening on http://{args.host}:{args.port}", flush=True)
        httpd.serve_forever()


if __name__ == "__main__":
    main()
