"""
Sub-6 GB All-in-GPU (ncmoe=0, 100% VRAM resident on 6 GB RTX 4050) Bit-vs-Expert Pareto Pipeline for Inkling-2-Mini.

Sequential, disk-safe sweep over Unsloth quant tiers:
  UD-IQ1_S (~70/128), UD-IQ1_M (~67/128), UD-IQ2_XXS (~63/128), UD-Q2_K_XL (~58/128)
For each quant:
  1. Downloads source GGUF only if needed (requires >= 14 GB D: free headroom).
  2. Collects (or reuses cached) 40-chunk Pure-English TechAgent imatrix under safe <=4350 MiB VRAM.
  3. Empirically probes the exact maximum expert count k_nc0 that satisfies:
       size_bytes < 6_000_000_000 AND ncmoe=0 ctx=8192 ctk=q8_0 ctv=q8_0 cuda_est <= 5450 MiB (100% GPU layers).
  4. Runs beta bakeoff (1/3, 0.5, 1.0) on WT2 PPL(20ch) + HumanEval@30 + GSM8K@30 + TechAgent@20 at ncmoe=0,
     streaming token-by-token into E:\\maple\\logs\\live_eval_stream.log.
  5. Deletes temp/source files immediately after each quant leg, keeps only the overall Sub-6GB All-in-GPU winner,
     and optionally runs the full Inkling suite (bench, wikitext2_ppl, humaneval, gsm8k, arc_v1, arc_v2, deepsearchqa, graphwalks).
"""

import argparse
import ctypes
import glob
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
import urllib.request

sys.path.insert(0, r"E:\maple\engine")
sys.path.insert(0, r"E:\maple\paper")
from laptop_kernel_tuning import apply_zen4_process_tuning
from live_stream import emit_banner, emit_info, emit_ranking_snapshot, C_CYAN, C_GREEN
from maple_profile_inkling2 import parse_beta, profile_inkling2
from maple_build_inkling2 import _Cursor, _align_up
from run_inkling_quant_pareto import acquire_gpu_lock, release_gpu_lock, llama_env, run_ppl

BIN = r"E:\llama-cpp-sm89\build_sm89\bin_custom_sm89"
ENG_DIR = r"E:\maple\engine"
OUT_DIR = r"D:\models\inkling2_maple"
SRC_DIR = r"D:\models\inkling2_source"
LOG_DIR = r"E:\maple\logs"
FAST_DL = r"E:\qwen4_maple\fast_download.py"
CORPUS = os.path.join(ENG_DIR, "calibration_corpus_inkling_tech_agent_8gb.txt")

QUANTS = {
    "UD-IQ1_S": (
        "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-IQ1_S.gguf",
        os.path.join(SRC_DIR, "Inkling-2-Mini-UD-IQ1_S.gguf"),
        7764293056,
    ),
    "UD-IQ1_M": (
        "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-IQ1_M.gguf",
        os.path.join(SRC_DIR, "Inkling-2-Mini-UD-IQ1_M.gguf"),
        8024442304,
    ),
    "UD-IQ2_XXS": (
        "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-IQ2_XXS.gguf",
        os.path.join(SRC_DIR, "Inkling-2-Mini-UD-IQ2_XXS.gguf"),
        8486237632,
    ),
    "UD-Q2_K_XL": (
        "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-Q2_K_XL.gguf",
        os.path.join(SRC_DIR, "Inkling-2-Mini-UD-Q2_K_XL.gguf"),
        9138716608,
    ),
}


def inspect_gguf_budget(src_path: str, n_src: int = 128) -> tuple[int, float]:
    file_size = os.path.getsize(src_path)
    with open(src_path, "rb") as f:
        buf = f.read(min(file_size, 64 * 1024 * 1024))
    cur = _Cursor(buf)
    if cur.unpack("<4s") != b"GGUF":
        raise ValueError(f"Bad GGUF: {src_path}")
    cur.unpack("<I")
    nt = cur.unpack("<Q")
    nkv = cur.unpack("<Q")
    align = 32
    for _ in range(nkv):
        k = cur.read_str()
        vt = cur.unpack("<I")
        if k == "general.alignment":
            align = int(cur.read_val(vt))
        else:
            cur.skip_val(vt)
    tlist = []
    for _ in range(nt):
        nm = cur.read_str()
        nd = cur.unpack("<I")
        _ = [cur.unpack("<Q") for _ in range(nd)]
        _ = cur.unpack("<I")
        ro = cur.unpack("<Q")
        tlist.append((nm, ro))
    tlist.sort(key=lambda x: x[1])
    off0 = _align_up(cur.off, align)
    non_exp = 0
    exp = 0
    for i, (nm, ro) in enumerate(tlist):
        nxt = tlist[i + 1][1] if i + 1 < len(tlist) else (file_size - off0)
        nb = nxt - ro
        if ".ffn_" in nm and "_exps." in nm:
            exp += nb
        else:
            non_exp += nb
    return non_exp, exp / float(n_src)


def probe_vram(model_path: str, ctx: int, ncmoe: int, ub: int = 512) -> tuple[bool, float]:
    cmd = [
        os.path.join(BIN, "llama-completion.exe"),
        "-m", model_path, "-c", str(ctx), "-ngl", "99", "-fa", "on",
        "-ctk", "q8_0", "-ctv", "q8_0", "-b", "512", "-ub", str(ub), "-fit", "off",
        "-n", "1", "-p", "Hi", "--no-conversation", "--verbose",
    ]
    if ncmoe > 0:
        cmd += ["-ncmoe", str(ncmoe), "--no-op-offload"]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=llama_env(), timeout=180)
    out = res.stdout + "\n" + res.stderr
    m_off = re.search(r"offloaded\s+(\d+)/(\d+)\s+layers", out)
    all_off = bool(m_off and m_off.group(1) == m_off.group(2))
    m_tot = re.search(r"CUDA0\s+total\s+buffer\s+size\s*=\s*([\d.]+)\s+MiB", out)
    if not m_tot:
        bufs = [float(x) for x in re.findall(r"CUDA0\s+\w+\s+buffer\s+size\s*=\s*([\d.]+)\s+MiB", out)]
        est = sum(bufs) if bufs else 99999.0
    else:
        est = float(m_tot.group(1))
    return (res.returncode == 0 and all_off), est


def wait_server(port: int, proc: subprocess.Popen):
    url = f"http://127.0.0.1:{port}/health"
    for _ in range(180):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200 and json.loads(resp.read().decode()).get("status") == "ok":
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError("Timed out waiting for llama-server /health")


def run_tech_agent_nc0(model_path: str, out_json: str, port: int = 8097) -> dict:
    srv_log = open(out_json + ".server.log", "w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            os.path.join(BIN, "llama-server.exe"),
            "-m", model_path, "-c", "8192", "-ngl", "99", "-fa", "on", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "-b", "512", "-ub", "512", "-t", "6", "-bs", "--poll", "50", "--prio", "2", "-fit", "off",
            "--cache-ram", "0", "-ctxcp", "0",
            "--port", str(port), "--reasoning-effort", "low", "--reasoning-budget", "384",
        ],
        stdout=srv_log, stderr=subprocess.STDOUT, env=llama_env(),
    )
    apply_zen4_process_tuning(proc, is_hybrid_ncmoe=False)
    try:
        wait_server(port, proc)
        subprocess.run([sys.executable, os.path.join(ENG_DIR, "eval_tech_agent.py"), "--port", str(port), "--max-tokens", "1024", "--out-json", out_json], check=True)
        return json.load(open(out_json, encoding="utf-8"))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        srv_log.close()


def ensure_source_ready(url: str, path: str, expected_bytes: int):
    if os.path.exists(path) and os.path.getsize(path) == expected_bytes:
        return
    need = expected_bytes + 5_500_000_000
    while shutil.disk_usage("D:\\").free < need:
        emit_info("WAIT", f"Sub6 Inkling {os.path.basename(path)} waiting disk (free={shutil.disk_usage('D:\\').free/1e9:.2f}G < need {need/1e9:.2f}G)", C_CYAN)
        time.sleep(30)
    emit_info("DL", f"Downloading {os.path.basename(path)} ({expected_bytes/1e9:.2f} GB)...", C_CYAN)
    subprocess.run([sys.executable, "-u", FAST_DL, "--url", url, "--out", path, "--workers", "2", "--chunk-mb", "2"], check=True)


def find_k_max_nc0(src_path: str, im_path: str, max_vram_mib: float, max_bytes: int) -> tuple[int, float]:
    non_exp, exp_per_k = inspect_gguf_budget(src_path, n_src=128)
    k = int((min(max_bytes, 4_850_000_000) - non_exp - 20_000_000) // exp_per_k)
    k = max(44, min(128, k))
    tmp_map = os.path.join(ENG_DIR, "_sub6_probe_map.json")
    tmp_gguf = os.path.join(OUT_DIR, "_sub6_probe_nc0.gguf")
    try:
        while k >= 40:
            profile_inkling2(im_path, tmp_map, target_k=k, num_layers=24, n_experts=128, beta=1.0 / 3.0)
            subprocess.run([sys.executable, os.path.join(ENG_DIR, "maple_build_inkling2.py"), "--source", src_path, "--map", tmp_map, "--output", tmp_gguf, "--source-experts", "128", "--target-experts", str(k)], check=True)
            sz = os.path.getsize(tmp_gguf)
            ok, est = probe_vram(tmp_gguf, ctx=8192, ncmoe=0, ub=512)
            print(f"  [Sub6 Probe k={k:3d}] size={sz/1e9:.4f} GB | ncmoe=0 ok={ok} est={est:.1f} MiB", flush=True)
            if ok and est <= max_vram_mib and sz < 6_000_000_000:
                return k, est
            step = max(2, int(math.ceil(max(est - max_vram_mib, 0.0) * 1048576.0 / exp_per_k)))
            k -= step
        raise RuntimeError(f"Could not fit {src_path} under {max_vram_mib} MiB at ncmoe=0")
    finally:
        for p in (tmp_map, tmp_gguf):
            if os.path.exists(p):
                os.remove(p)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quants", default="UD-IQ1_S,UD-IQ1_M,UD-IQ2_XXS,UD-Q2_K_XL")
    p.add_argument("--max-vram-mib", type=float, default=5015.0)
    p.add_argument("--max-bytes", type=int, default=5_200_000_000)
    p.add_argument("--chunks", type=int, default=40)
    p.add_argument("--skip-full", action="store_true")
    p.add_argument("--keep-source", action="store_true")
    args = p.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(SRC_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    summary_path = os.path.join(LOG_DIR, "inkling_sub6gb_pareto_summary.json")
    all_results = json.load(open(summary_path, encoding="utf-8")) if os.path.exists(summary_path) else {"quants": {}}

    q_list = [q.strip() for q in args.quants.split(",") if q.strip()]
    best_overall = None

    for q in q_list:
        if q not in QUANTS:
            raise ValueError(f"Unsupported quant {q}")
        url, src_path, exp_bytes = QUANTS[q]
        ensure_source_ready(url, src_path, exp_bytes)

        acquire_gpu_lock(f"inkling_sub6_{q}")
        try:
            emit_banner(f"INKLING SUB-6GB ALL-IN-GPU (ncmoe=0): {q}")
            im_path = os.path.join(SRC_DIR, f"imatrix_{q}_tech_agent.gguf")
            if not (os.path.exists(im_path) and os.path.getsize(im_path) > 40_000_000):
                im_nc = 0
                for nc in (12, 14, 16, 18, 20, 22, 24):
                    ok, est = probe_vram(src_path, ctx=512, ncmoe=nc, ub=512)
                    print(f"  [Src Imatrix Probe nc={nc}] ok={ok} est={est:.1f} MiB", flush=True)
                    if ok and est <= 4350.0:
                        im_nc = nc
                        break
                emit_info("IMATRIX", f"Collecting Inkling {q} {args.chunks}-chunk Pure-English imatrix (ncmoe={im_nc})...", C_CYAN)
                cmd_im = [
                    os.path.join(BIN, "llama-imatrix.exe"),
                    "-m", src_path, "-f", CORPUS, "-o", im_path, "--output-format", "gguf",
                    "-c", "512", "-b", "512", "-ub", "512", "-ngl", "99", "-fa", "on", "-t", "6", "-C", "0x555", "--prio", "2", "--poll", "50",
                    "--parse-special", "--no-ppl", "--chunks", str(args.chunks),
                ]
                if im_nc > 0:
                    cmd_im += ["-ncmoe", str(im_nc), "--no-op-offload", "-lm", "none"]
                with open(os.path.join(LOG_DIR, f"inkling2_sub6_{q}_imatrix.log"), "w", encoding="utf-8") as lf:
                    res = subprocess.run(cmd_im, stdout=lf, stderr=subprocess.STDOUT, env=llama_env(), timeout=2400)
                if res.returncode != 0:
                    raise RuntimeError(f"llama-imatrix failed for {q}: rc={res.returncode}")

            k_nc0, vram_est = find_k_max_nc0(src_path, im_path, args.max_vram_mib, args.max_bytes)
            emit_info("BUDGET", f"Inkling {q} max all-in-GPU ncmoe=0: k={k_nc0}/128 ({vram_est:.1f} MiB @ ctx=8192)", C_GREEN)

            betas = [("b033", "1/3"), ("b050", "0.5"), ("b100", "1.0")]
            bake_rows = {}
            maps = {}
            for tag, bstr in betas:
                mp = os.path.join(ENG_DIR, f"inkling2_sub6_map_{q}_{k_nc0}exp_{tag}.json")
                profile_inkling2(im_path, mp, target_k=k_nc0, num_layers=24, n_experts=128, beta=parse_beta(bstr))
                maps[tag] = mp

                cand = os.path.join(OUT_DIR, f"_cand_sub6_{q}.gguf")
                if os.path.exists(cand):
                    os.remove(cand)
                subprocess.run([sys.executable, os.path.join(ENG_DIR, "maple_build_inkling2.py"), "--source", src_path, "--map", mp, "--output", cand, "--source-experts", "128", "--target-experts", str(k_nc0)], check=True)
                sz = os.path.getsize(cand)
                emit_banner(f"BAKEOFF INKLING SUB-6GB {q} {k_nc0}exp ({tag}, ncmoe=0)")
                ppl20, se20 = run_ppl(cand, ncmoe=0, chunks=20)
                emit_info("PPL", f"Inkling Sub6 {q} {k_nc0}exp {tag}: WT2 PPL(20ch) = {ppl20:.4f} +/- {se20:.4f}", C_GREEN)

                dev_json = os.path.join(LOG_DIR, f"bakeoff_sub6_inkling_{q}_{k_nc0}exp_{tag}.json")
                subprocess.run([
                    sys.executable, os.path.join(ENG_DIR, "benchmark_inkling2.py"),
                    "--model", cand, "--out-json", dev_json,
                    "--port", "8097", "--ctx", "8192", "--ncmoe", "0", "--ctk", "q8_0", "--ctv", "q8_0",
                    "--max-tokens", "1024", "--reasoning-effort", "low", "--reasoning-budget", "384",
                    "--suites", "humaneval,gsm8k", "--limit-he", "30", "--limit-gsm", "30",
                ], check=True)
                res_dev = json.load(open(dev_json, encoding="utf-8"))

                ta_json = os.path.join(LOG_DIR, f"bakeoff_sub6_inkling_{q}_{k_nc0}exp_{tag}_agent20.json")
                res_ta = run_tech_agent_nc0(cand, ta_json, port=8097)

                he = res_dev["metrics"]["humaneval"]["pass_at_1_pct"]
                gsm = res_dev["metrics"]["gsm8k"]["acc_pct"]
                ta = res_ta["acc_pct"]
                score = 0.40 * ta + 0.35 * he + 0.25 * gsm - 0.50 * max(ppl20 - 15.0, 0.0)
                bake_rows[tag] = {
                    "quant": q, "k_target": k_nc0, "beta": bstr, "ncmoe": 0,
                    "vram_est_mib": round(vram_est, 2), "size_bytes": sz,
                    "ppl_20ch": ppl20, "ppl_se": se20,
                    "humaneval_30": he, "gsm8k_30": gsm, "tech_agent_20": ta,
                    "tech_agent_cats": res_ta.get("by_category"),
                    "composite_score": round(score, 3),
                }
                os.remove(cand)

            best_tag = max(bake_rows.keys(), key=lambda t: bake_rows[t]["composite_score"])
            all_results["quants"][q] = {"k_target": k_nc0, "winner": best_tag, "candidates": bake_rows}
            best_row = bake_rows[best_tag]

            # Build quant winner checkpoint only if better than current overall winner
            prev_score = best_overall["composite_score"] if best_overall else -1e9
            if best_row["composite_score"] > prev_score:
                if best_overall and os.path.exists(best_overall["gguf_path"]):
                    os.remove(best_overall["gguf_path"])
                win_gguf = os.path.join(OUT_DIR, f"Inkling-2-Mini-MAPLE-Sub6GPU-{k_nc0}exp-TechAgent-{q}.gguf")
                subprocess.run([sys.executable, os.path.join(ENG_DIR, "maple_build_inkling2.py"), "--source", src_path, "--map", maps[best_tag], "--output", win_gguf, "--source-experts", "128", "--target-experts", str(k_nc0)], check=True)
                best_overall = {**best_row, "beta_tag": best_tag, "gguf_path": win_gguf}
                all_results["overall_winner"] = best_overall

            with open(summary_path, "w", encoding="utf-8") as sf:
                json.dump(all_results, sf, indent=2)
            emit_banner(f"INKLING SUB-6GB {q} BEST: {best_tag} | score={best_row['composite_score']}")
            emit_ranking_snapshot(f"Leaderboard after Inkling Sub6 {q}")

            if not args.keep_source and os.path.exists(src_path):
                os.remove(src_path)
            if q not in ("UD-Q2_K_XL",) and os.path.exists(im_path):
                os.remove(im_path)
        finally:
            release_gpu_lock()

    if not args.skip_full and best_overall and os.path.exists(best_overall["gguf_path"]):
        acquire_gpu_lock("inkling_sub6_full")
        try:
            emit_banner(f"INKLING SUB-6GB CHAMPION FULL SUITE: {os.path.basename(best_overall['gguf_path'])}")
            subprocess.run([
                sys.executable, os.path.join(ENG_DIR, "benchmark_inkling2.py"),
                "--model", best_overall["gguf_path"],
                "--out-json", os.path.join(LOG_DIR, f"inkling2_maple_sub6_champion_{best_overall['quant']}_{best_overall['k_target']}exp_full.json"),
                "--port", "8097", "--ctx", "8192", "--ncmoe", "0", "--ctk", "q8_0", "--ctv", "q8_0",
                "--max-tokens", "1024", "--reasoning-effort", "low", "--reasoning-budget", "384",
                "--suites", "bench,wikitext2_ppl,humaneval,gsm8k,arc_v1,arc_v2,deepsearchqa,graphwalks",
                "--bench-reps", "10", "--ppl-chunks", "40", "--limit-he", "164", "--limit-gsm", "100",
                "--limit-arc1", "40", "--limit-arc2", "40", "--limit-dsq", "50", "--limit-gw", "25", "--gw-max-chars", "20000",
            ], check=True)
            emit_ranking_snapshot("Leaderboard after Inkling Sub-6GB Champion Full Suite")
        finally:
            release_gpu_lock()


if __name__ == "__main__":
    main()
