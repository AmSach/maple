"""
Sub-6 GB English-Focused MAPLE Pruning & Eval Pipeline for Qwen4-35B-A3B.

Kills multilingual calibration/benchmarks and prunes 128exp (7.76 GB) -> 88exp (~5.96 GB, < 6.00 GB)
after collecting an English-only, zero-contamination imatrix across prose, MMLU-aux, GSM8K-train,
MBPP/systems code, ARC-Challenge-train, and Tool/JSON specs.

Quality gate: checks 20ch WikiText-2 PPL <= 11.2 before committing to the full non-multilingual
general-purpose suite (vram, bench, wikitext2_ppl, tool_probe, mmlu, arc_c, mmlu_pro, gsm8k, humaneval).
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, r"E:\maple\paper")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_mutex import gpu_lock
from eval_qwen4 import ensure_split2_hardlink, probe_vram_and_ncmoe
from maple_profile_qwen4 import build_qwen4_map
from maple_slice_qwen4 import slice_qwen4_gguf

BIN_DIR = r"D:\tools\llama-cpp-b13004"
MOD_DIR = r"D:\models\qwen4_maple"
PROJ_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(PROJ_DIR, "logs")
CORPUS_EN = os.path.join(PROJ_DIR, "calibration_corpus_qwen4_english.txt")
WT_TEST = r"C:\Users\amans\.gemini\antigravity\brain\6a0067ca-8615-42cc-948d-72d2d8f5f3dc\scratch\eval_data\wikitext2_raw_test.txt"

SRC_128 = os.path.join(MOD_DIR, "Qwen4-35B-A3B-MAPLE-128exp-UD-IQ2_S-00001-of-00002.gguf")
PLE = os.path.join(MOD_DIR, "Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf")


def llama_env():
    env = os.environ.copy()
    env["PATH"] = f"{BIN_DIR};" + env.get("PATH", "")
    return env


def find_min_ncmoe_fine(model_path: str, ple_path: str | None, ctx: int = 8192) -> int:
    for nc in (0, 4, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26):
        res = probe_vram_and_ncmoe(
            model_path,
            ctx=ctx,
            ncmoe=nc,
            ple_path=ple_path,
            log_path=os.path.join(LOG_DIR, f"probe_{os.path.basename(model_path)}_nc{nc}.log"),
        )
        print(f"  [ncmoe probe] nc={nc}: ok={res['ok']} est_vram={res['cuda_total_est_mib']} MiB offload={res['offload']}", flush=True)
        m = re.search(r"offloaded\s+(\d+)/(\d+)", str(res["offload"]))
        all_off = bool(m and m.group(1) == m.group(2))
        if res["ok"] and res["cuda_total_est_mib"] < 4700.0 and all_off:
            return nc
    return 16


def run_ppl_20ch(model_path: str, ple_path: str, ncmoe: int) -> tuple[float, float]:
    cmd = [
        os.path.join(BIN_DIR, "llama-perplexity.exe"),
        "-m", model_path,
        "-f", WT_TEST,
        "-c", "512",
        "-ngl", "99",
        "-fa", "on",
        "-t", "6",
        "--chunks", "20",
        "--lazy-mode", "on",
        "-ot", "per_layer_token_embd=CPU",
        "--ple", ple_path,
    ]
    if ncmoe > 0:
        cmd += ["-ncmoe", str(ncmoe)]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=llama_env(), timeout=900)
    out = res.stdout + "\n" + res.stderr
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([\d.]+)\s*\+/-\s*([\d.]+)", out)
    if not m:
        raise RuntimeError(f"PPL failed: {out[-1000:]}")
    return float(m.group(1)), float(m.group(2))


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    if not os.path.exists(CORPUS_EN):
        subprocess.run([sys.executable, os.path.join(PROJ_DIR, "build_english_corpus.py")], check=True)

    target_k = 88
    im_en = os.path.join(MOD_DIR, "tmp_imatrix_UD-IQ2_S_k128_english.gguf")
    mpath = os.path.join(PROJ_DIR, f"qwen4_map_UD-IQ2_S_k{target_k}_english.json")
    dst_88 = os.path.join(MOD_DIR, f"Qwen4-35B-A3B-MAPLE-{target_k}exp-EN-UD-IQ2_S-00001-of-00002.gguf")
    out_eval = os.path.join(LOG_DIR, f"eval_qwen4_UD-IQ2_S_k{target_k}_en.json")

    ensure_split2_hardlink(SRC_128, PLE)

    with gpu_lock():
        if not (os.path.exists(im_en) and os.path.getsize(im_en) > 50_000_000):
            t0 = time.time()
            print("[*] Collecting pure-English imatrix on Qwen4-128exp (24 chunks, ncmoe=26)...", flush=True)
            cmd_im = [
                os.path.join(BIN_DIR, "llama-imatrix.exe"),
                "-m", SRC_128,
                "-f", CORPUS_EN,
                "-o", im_en,
                "--output-format", "gguf",
                "-ngl", "99",
                "-fa", "on",
                "--parse-special",
                "-c", "512",
                "-t", "6",
                "--no-ppl",
                "--chunks", "24",
                "--lazy-mode", "on",
                "-ot", "per_layer_token_embd=CPU",
                "-ncmoe", "26",
                "--ple", PLE,
            ]
            res = subprocess.run(cmd_im, capture_output=True, text=True, encoding="utf-8", errors="replace", env=llama_env(), timeout=2400)
            with open(os.path.join(LOG_DIR, "imatrix_k128_english.log"), "w", encoding="utf-8") as f:
                f.write(res.stdout + "\n" + res.stderr)
            if res.returncode != 0:
                raise RuntimeError(f"llama-imatrix failed rc={res.returncode}")
            print(f"[+] Saved English imatrix {im_en} ({os.path.getsize(im_en):,} B) in {time.time()-t0:.1f}s", flush=True)

    build_qwen4_map(im_en, mpath, target_k, num_layers=40, n_experts=128)
    if os.path.exists(dst_88):
        os.remove(dst_88)
    sz = slice_qwen4_gguf(
        SRC_128,
        mpath,
        dst_88,
        source_experts=128,
        target_experts=target_k,
        strip_mtp=False,
        strip_ple=False,
        drop_split_kv=False,
        model_name=f"Qwen4-35B-A3B-MAPLE-{target_k}exp-EN",
    )
    ensure_split2_hardlink(dst_88, PLE)
    if os.path.exists(im_en):
        os.remove(im_en)
        print(f"[del] Removed temp imatrix {im_en}", flush=True)

    assert sz < 6_000_000_000, f"Size {sz} exceeds 6.00 GB limit!"

    with gpu_lock():
        nc88 = find_min_ncmoe_fine(dst_88, PLE, ctx=8192)
        ppl20, se20 = run_ppl_20ch(dst_88, PLE, nc88)
        print(f"[gate] Qwen4-{target_k}exp-EN ({sz/1e9:.3f} GB, ncmoe={nc88}): WT2-20ch PPL = {ppl20:.4f} +/- {se20:.4f}", flush=True)

    gate_info = {
        "model": dst_88,
        "size_bytes": sz,
        "ncmoe": nc88,
        "wt2_20ch_ppl": ppl20,
        "wt2_20ch_se": se20,
        "passed_gate": ppl20 <= 11.2,
    }
    with open(os.path.join(LOG_DIR, f"gate_UD-IQ2_S_k{target_k}_en.json"), "w", encoding="utf-8") as f:
        json.dump(gate_info, f, indent=2)

    if ppl20 > 11.2:
        print(f"[!] Quality gate FAILED (20ch PPL={ppl20:.4f} > 11.2 vs 128exp=8.93). Deleting bloated checkpoint or keeping only if reviewed.", flush=True)
        return

    print("\n[+] Gate PASSED! Running full English general-purpose suite (NO multilingual MGSM)...", flush=True)
    cmd_eval = [
        sys.executable, os.path.join(PROJ_DIR, "eval_qwen4.py"),
        "--model", dst_88,
        "--out-json", out_eval,
        "--ncmoe", str(nc88),
        "--ctx", "8192",
        "--reasoning-effort", "off",
        "--suites", "vram,bench,wikitext2_ppl,tool_probe,mmlu,arc_c,mmlu_pro,gsm8k,humaneval",
        "--ple", PLE,
    ]
    subprocess.run(cmd_eval, check=True)
    print(f"[+] Completed Qwen4-{target_k}exp-EN -> {out_eval}", flush=True)


if __name__ == "__main__":
    main()
