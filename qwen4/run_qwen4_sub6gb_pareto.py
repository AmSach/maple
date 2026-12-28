"""
Sub-6 GB All-in-GPU (ncmoe=0 for all 40 compute/MoE layers on 6 GB RTX 4050) Bit-vs-Expert Pareto Pipeline for Qwen4-35B-A3B.

Sequential, disk-safe sweep over Unsloth quant tiers:
  UD-IQ1_S (~104/256), UD-IQ1_M (~92/256), UD-IQ2_XXS (~86/256), UD-IQ2_S (~76/256)
Split-2 Engram PLE reuses D:\\models\\qwen4_maple\\Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf via NTFS hardlink + --lazy-mode on.
For each quant:
  1. Downloads -00001 split only if needed (requires >= 15 GB D: free headroom).
  2. Collects 48-chunk Pure-English TechAgent imatrix under safe <=4350 MiB VRAM.
  3. Empirically probes the maximum expert count k_nc0 satisfying:
       Split-1 size_bytes < 6_000_000_000 AND ncmoe=0 ctx=8192 ctk=q8_0 ctv=q8_0 all_41_layers_offloaded AND cuda_est <= 5450 MiB.
  4. Runs beta bakeoff (1/3, 0.5, 1.0) on WT2 PPL(20ch) + HumanEval@30 + GSM8K@30 + TechAgent@20 at ncmoe=0.
  5. Deletes temp/source immediately, preserves overall Sub-6GB All-in-GPU winner, and runs full Qwen4 suite in off and low modes.
"""

import argparse
import ctypes
import json
import math
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "1")
try:
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

import re
import shutil
import subprocess
import sys
import time
import gguf

sys.path.insert(0, r"E:\qwen4_maple")
sys.path.insert(0, r"E:\maple\engine")
sys.path.insert(0, r"E:\maple\paper")
from live_stream import emit_banner, emit_info, emit_ranking_snapshot, C_CYAN, C_GREEN
from eval_qwen4 import ensure_split2_hardlink, probe_vram_and_ncmoe
from maple_profile_qwen4 import build_qwen4_map, parse_beta
from maple_slice_qwen4 import slice_qwen4_gguf
from run_qwen4_tech_agent import (
    acquire_gpu_lock, release_gpu_lock, compute_max_k_under_budget,
    collect_tech_agent_imatrix, patch_split_tensors_count, run_ppl, run_tech_agent_eval,
)

BIN_DIR = r"E:\llama-cpp-sm89\build_sm89\bin_custom_sm89"
MOD_DIR = r"D:\models\qwen4_maple"
SRC_DIR = r"D:\models\qwen4_source"
PROJ_DIR = r"E:\qwen4_maple"
LOG_DIR = r"E:\qwen4_maple\logs"
PLE_PATH = os.path.join(MOD_DIR, "Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf")
FAST_DL = os.path.join(PROJ_DIR, "fast_download.py")

QUANTS = {
    "UD-IQ1_S": (
        "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
        os.path.join(SRC_DIR, "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"),
        9752076384,
    ),
    "UD-IQ1_M": (
        "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf",
        os.path.join(SRC_DIR, "Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf"),
        10825818208,
    ),
    "UD-IQ2_XXS": (
        "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        os.path.join(SRC_DIR, "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"),
        11876524128,
    ),
    "UD-IQ2_S": (
        "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf",
        os.path.join(SRC_DIR, "Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf"),
        14020075616,
    ),
}


def split2_for(path1: str) -> str:
    return path1[:-len("-00001-of-00002.gguf")] + "-00002-of-00002.gguf"


def ensure_source_ready(url: str, path: str, expected_bytes: int):
    if not os.path.exists(PLE_PATH):
        raise FileNotFoundError(f"Missing shared PLE: {PLE_PATH}")
    ensure_split2_hardlink(path, PLE_PATH)
    if os.path.exists(path) and os.path.getsize(path) == expected_bytes:
        return
    need = expected_bytes + 6_000_000_000
    while shutil.disk_usage("D:\\").free < need:
        emit_info("WAIT", f"Sub6 Qwen4 {os.path.basename(path)} waiting disk (free={shutil.disk_usage('D:\\').free/1e9:.2f}G < need {need/1e9:.2f}G)", C_CYAN)
        time.sleep(30)
    emit_info("DL", f"Downloading {os.path.basename(path)} ({expected_bytes/1e9:.2f} GB)...", C_CYAN)
    subprocess.run([sys.executable, "-u", FAST_DL, "--url", url, "--out", path, "--workers", "2", "--chunk-mb", "2"], check=True)


def find_k_max_nc0(src_path: str, im_path: str, q: str, max_vram_mib: float, max_bytes: int) -> tuple[int, int, float]:
    k_init, budget_info = compute_max_k_under_budget(src_path, max_bytes=min(max_bytes, 5_350_000_000), n_src=256)
    bytes_per_exp = max(float(budget_info["bytes_per_expert"]), 1.0)
    k = k_init
    tmp_map = os.path.join(PROJ_DIR, f"_sub6_probe_{q}.json")
    cand = os.path.join(MOD_DIR, f"_sub6_probe_{q}-00001-of-00002.gguf")
    cand2 = split2_for(cand)
    try:
        while k >= 32:
            build_qwen4_map(im_path, tmp_map, target_k=k, num_layers=40, n_experts=256, beta=1.0 / 3.0)
            if os.path.exists(cand):
                os.remove(cand)
            sz = slice_qwen4_gguf(
                src_path, tmp_map, cand,
                source_experts=256, target_experts=k,
                strip_mtp=True, strip_ple=False, drop_split_kv=False,
                model_name=f"Qwen4-35B-A3B-Sub6Probe-{k}exp-{q}",
            )
            split_total = len(gguf.GGUFReader(cand, "r").tensors) + 1
            ensure_split2_hardlink(cand, PLE_PATH)
            patch_split_tensors_count(cand2, split_total)
            res = probe_vram_and_ncmoe(cand, ctx=8192, ncmoe=0, ple_path=PLE_PATH, log_path=os.path.join(LOG_DIR, f"probe_sub6_{q}_k{k}.log"))
            m = re.search(r"offloaded\s+(\d+)/(\d+)", str(res["offload"]))
            all_off = bool(m and m.group(1) == m.group(2))
            est = float(res["cuda_total_est_mib"])
            print(f"  [Qwen4 Sub6 Probe k={k:3d}] sz={sz/1e9:.4f} GB | nc=0 ok={res['ok']} all_off={all_off} est={est:.2f} MiB", flush=True)
            if res["ok"] and all_off and est <= max_vram_mib and sz < 6_000_000_000:
                return k, split_total, est
            step = max(4, int(math.ceil(max(est - max_vram_mib, 0.0) * 1048576.0 / bytes_per_exp)))
            k -= step
        raise RuntimeError(f"Could not fit Qwen4 {q} under {max_vram_mib} MiB at ncmoe=0")
    finally:
        for p in (tmp_map, cand, cand2):
            if os.path.exists(p):
                os.remove(p)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quants", default="UD-IQ1_S,UD-IQ1_M,UD-IQ2_XXS,UD-IQ2_S")
    p.add_argument("--max-vram-mib", type=float, default=4650.0)
    p.add_argument("--max-bytes", type=int, default=5_450_000_000)
    p.add_argument("--chunks", type=int, default=48)
    p.add_argument("--effort", default="low", choices=("off", "low"))
    p.add_argument("--skip-full", action="store_true")
    p.add_argument("--keep-source", action="store_true")
    args = p.parse_args()

    os.makedirs(MOD_DIR, exist_ok=True)
    os.makedirs(SRC_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    summary_path = os.path.join(LOG_DIR, "qwen4_sub6gb_pareto_summary.json")
    all_results = json.load(open(summary_path, encoding="utf-8")) if os.path.exists(summary_path) else {"quants": {}}

    q_list = [q.strip() for q in args.quants.split(",") if q.strip()]
    best_overall = None

    for q in q_list:
        if q not in QUANTS:
            raise ValueError(f"Unsupported quant {q}")
        url, src_path, exp_bytes = QUANTS[q]
        ensure_source_ready(url, src_path, exp_bytes)

        acquire_gpu_lock(f"qwen4_sub6_{q}")
        try:
            emit_banner(f"QWEN4 SUB-6GB ALL-IN-GPU (ncmoe=0): {q}")
            im_path = os.path.join(SRC_DIR, f"qwen4_{q}_sub6_tech_agent_imatrix.gguf")
            src_nc = 28
            for nc in (24, 28, 32, 36, 40, 44):
                res = probe_vram_and_ncmoe(src_path, ctx=512, ncmoe=nc, ple_path=PLE_PATH, log_path=os.path.join(LOG_DIR, f"probe_sub6src_{q}_nc{nc}.log"))
                m = re.search(r"offloaded\s+(\d+)/(\d+)", str(res["offload"]))
                all_off = bool(m and m.group(1) == m.group(2))
                if res["ok"] and all_off and res["cuda_total_est_mib"] <= 4060.0:
                    src_nc = nc
                    break
            collect_tech_agent_imatrix(src_path, im_path, src_ncmoe=src_nc, chunks=args.chunks, log_p=os.path.join(LOG_DIR, f"qwen4_{q}_sub6_imatrix.log"))

            try:
                k_nc0, split_total, vram_est = find_k_max_nc0(src_path, im_path, q, args.max_vram_mib, args.max_bytes)
            except RuntimeError as exc:
                emit_info("SKIP", f"Qwen4 Sub-6GB {q} skipped: {exc}", C_YELLOW)
                all_results["quants"][q] = {"quant": q, "skipped": True, "reason": str(exc)}
                with open(summary_path, "w", encoding="utf-8") as sf:
                    json.dump(all_results, sf, indent=2)
                continue
            emit_info("BUDGET", f"Qwen4 {q} max all-in-GPU ncmoe=0: k={k_nc0}/256 ({vram_est:.1f} MiB @ ctx=8192)", C_GREEN)

            betas = [("b033", "1/3"), ("b050", "0.5"), ("b100", "1.0")]
            bake_rows = {}
            maps = {}
            for tag, bstr in betas:
                mp = os.path.join(PROJ_DIR, f"qwen4_sub6_map_{q}_k{k_nc0}_{tag}.json")
                build_qwen4_map(im_path, mp, target_k=k_nc0, num_layers=40, n_experts=256, beta=parse_beta(bstr))
                maps[tag] = mp

                cand = os.path.join(MOD_DIR, f"_cand_sub6_{q}-00001-of-00002.gguf")
                if os.path.exists(cand):
                    os.remove(cand)
                sz = slice_qwen4_gguf(
                    src_path, mp, cand,
                    source_experts=256, target_experts=k_nc0,
                    strip_mtp=True, strip_ple=False, drop_split_kv=False,
                    model_name=f"Qwen4-35B-A3B-MAPLE-Sub6GPU-{k_nc0}exp-{q}",
                )
                ensure_split2_hardlink(cand, PLE_PATH)
                patch_split_tensors_count(split2_for(cand), split_total)

                emit_banner(f"BAKEOFF QWEN4 SUB-6GB {q} {k_nc0}exp ({tag}, ncmoe=0)")
                ppl20, se20 = run_ppl(cand, PLE_PATH, ncmoe=0, chunks=20)
                emit_info("PPL", f"Qwen4 Sub6 {q} {k_nc0}exp {tag}: WT2 PPL(20ch) = {ppl20:.2f} +/- {se20:.2f}", C_GREEN)

                dev_json = os.path.join(LOG_DIR, f"bakeoff_sub6_q4_{q}_k{k_nc0}_{tag}.json")
                subprocess.run([
                    sys.executable, os.path.join(PROJ_DIR, "eval_qwen4.py"),
                    "--model", cand, "--ple", PLE_PATH, "--out-json", dev_json,
                    "--ncmoe", "0", "--ctx", "8192", "--reasoning-effort", args.effort,
                    "--max-tokens", "1536", "--suites", "humaneval,gsm8k", "--limit-he", "30", "--limit-gsm", "30",
                ], check=True)
                res_dev = json.load(open(dev_json, encoding="utf-8"))

                ta_json = os.path.join(LOG_DIR, f"bakeoff_sub6_q4_{q}_k{k_nc0}_{tag}_agent20.json")
                res_ta = run_tech_agent_eval(cand, 0, args.effort, ta_json, split_total=split_total)

                he = res_dev["metrics"]["humaneval"]["pass_at_1_pct"]
                gsm = res_dev["metrics"]["gsm8k"]["acc_pct"]
                ta = res_ta["acc_pct"]
                score = 0.40 * ta + 0.35 * he + 0.25 * gsm - 0.50 * max(ppl20 - 9.0, 0.0)
                bake_rows[tag] = {
                    "quant": q, "k_target": k_nc0, "beta": bstr, "ncmoe": 0,
                    "vram_est_mib": round(vram_est, 2), "size_bytes": sz,
                    "ppl_20ch": ppl20, "ppl_se": se20,
                    "humaneval_30": he, "gsm8k_30": gsm, "tech_agent_20": ta,
                    "tech_agent_cats": res_ta.get("by_category"),
                    "composite_score": round(score, 3),
                }
                os.remove(cand)
                if os.path.exists(split2_for(cand)):
                    os.remove(split2_for(cand))

            best_tag = max(bake_rows.keys(), key=lambda t: bake_rows[t]["composite_score"])
            all_results["quants"][q] = {"k_target": k_nc0, "winner": best_tag, "candidates": bake_rows}
            best_row = bake_rows[best_tag]

            prev_score = best_overall["composite_score"] if best_overall else -1e9
            if best_row["composite_score"] > prev_score:
                if best_overall and os.path.exists(best_overall["gguf_path"]):
                    os.remove(best_overall["gguf_path"])
                    if os.path.exists(split2_for(best_overall["gguf_path"])):
                        os.remove(split2_for(best_overall["gguf_path"]))
                win1 = os.path.join(MOD_DIR, f"Qwen4-35B-A3B-MAPLE-Sub6GPU-{k_nc0}exp-TechAgent-{q}-00001-of-00002.gguf")
                slice_qwen4_gguf(
                    src_path, maps[best_tag], win1,
                    source_experts=256, target_experts=k_nc0,
                    strip_mtp=True, strip_ple=False, drop_split_kv=False,
                    model_name=f"Qwen4-35B-A3B-MAPLE-Sub6GPU-{k_nc0}exp-TechAgent-{q}",
                )
                ensure_split2_hardlink(win1, PLE_PATH)
                patch_split_tensors_count(split2_for(win1), split_total)
                best_overall = {**best_row, "beta_tag": best_tag, "gguf_path": win1, "split_total": split_total}
                all_results["overall_winner"] = best_overall

            with open(summary_path, "w", encoding="utf-8") as sf:
                json.dump(all_results, sf, indent=2)
            emit_banner(f"QWEN4 SUB-6GB {q} BEST: {best_tag} | score={best_row['composite_score']}")
            emit_ranking_snapshot(f"Leaderboard after Qwen4 Sub6 {q}")
        finally:
            if not args.keep_source and os.path.exists(src_path):
                os.remove(src_path)
            sp2 = split2_for(src_path)
            if os.path.abspath(sp2) != os.path.abspath(PLE_PATH) and os.path.exists(sp2):
                os.remove(sp2)
            if os.path.exists(im_path):
                os.remove(im_path)
            release_gpu_lock()

    if not args.skip_full and best_overall and os.path.exists(best_overall["gguf_path"]):
        win1 = best_overall["gguf_path"]
        patch_split_tensors_count(split2_for(win1), best_overall["split_total"])
        for eff in ("low", "off"):
            acquire_gpu_lock(f"qwen4_sub6_full_{eff}")
            try:
                emit_banner(f"QWEN4 SUB-6GB CHAMPION FULL ({eff}): {os.path.basename(win1)}")
                full_json = os.path.join(LOG_DIR, f"qwen4_sub6_champion_{best_overall['quant']}_k{best_overall['k_target']}_{eff}.json")
                subprocess.run([
                    sys.executable, os.path.join(PROJ_DIR, "eval_qwen4.py"),
                    "--model", win1, "--ple", PLE_PATH, "--out-json", full_json,
                    "--ncmoe", "0", "--ctx", "8192", "--reasoning-effort", eff,
                    "--max-tokens", "1536", "--reasoning-budget", "512" if eff == "low" else "0",
                    "--suites", "vram,bench,wikitext2_ppl,tool_probe,mmlu,arc_c,mmlu_pro,gsm8k,humaneval",
                ], check=True)
                ta_full = os.path.join(LOG_DIR, f"qwen4_sub6_champion_{best_overall['quant']}_k{best_overall['k_target']}_{eff}_agent20.json")
                run_tech_agent_eval(win1, 0, eff, ta_full, split_total=best_overall["split_total"])
                emit_ranking_snapshot(f"Leaderboard after Qwen4 Sub-6GB Full ({eff})")
            finally:
                release_gpu_lock()


if __name__ == "__main__":
    main()
