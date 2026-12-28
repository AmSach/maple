"""
Parameterized Sub-8 GB (< 7.95 GB) Pure-English TechAgent Pareto Runner for Inkling-2-Mini.

Allows comparing alternative base quantizations (e.g. UD-Q2_K_XL ~107exp or UD-IQ2_XXS ~118exp)
head-to-head against UD-IQ3_XXS (~81exp) on the exact same Pure-English TechAgent evaluation
and baking off beta in {1/3, 0.5, 1.0} inside strict disk headroom.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

import gguf
import psutil

sys.path.insert(0, r"E:\maple\engine")
from laptop_kernel_tuning import apply_zen4_process_tuning
from live_stream import emit_banner, emit_info, emit_ranking_snapshot, C_CYAN, C_GREEN, C_YELLOW

BIN = r"E:\llama-cpp-sm89\build_sm89\bin_custom_sm89"
LOCK_PATH = r"C:\Users\amans\.gemini\antigravity\brain\6a0067ca-8615-42cc-948d-72d2d8f5f3dc\scratch\gpu.lock"
SRC_DIR = r"D:\models\inkling2_source"
OUT_DIR = r"D:\models\inkling2_maple"
ENG_DIR = r"E:\maple\engine"
LOG_DIR = r"E:\maple\logs"
TECH_CORPUS = r"E:\maple\engine\calibration_corpus_inkling_tech_agent_8gb.txt"
WT_TXT = r"C:\Users\amans\.gemini\antigravity\brain\6a0067ca-8615-42cc-948d-72d2d8f5f3dc\scratch\eval_data\wikitext2_raw_test.txt"
MAX_TARGET_BYTES = 7_950_000_000


def acquire_gpu_lock(owner: str):
    while True:
        try:
            fd = os.open(LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, json.dumps({"pid": os.getpid(), "owner": owner, "ts": time.time()}).encode())
            os.close(fd)
            break
        except FileExistsError:
            try:
                info = json.loads(open(LOCK_PATH).read())
                if info.get("pid") and not psutil.pid_exists(info["pid"]):
                    os.remove(LOCK_PATH)
                    continue
            except Exception:
                pass
            time.sleep(10)
    for _ in range(15):
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
        if r.returncode == 0 and int(float(r.stdout.strip().splitlines()[0])) < 1300:
            return
        time.sleep(2)


def release_gpu_lock():
    if os.path.exists(LOCK_PATH):
        os.remove(LOCK_PATH)


def llama_env():
    env = os.environ.copy()
    env["PATH"] = f"{BIN};" + env.get("PATH", "")
    env.setdefault("OMP_NUM_THREADS", "4")
    return env


def compute_max_k_under_budget(src_path: str, max_bytes: int = MAX_TARGET_BYTES, n_src: int = 128) -> int:
    from maple_build_inkling2 import _Cursor, _align_up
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
    k_max = int((max_bytes - non_exp - 24_000_000) // (exp / float(n_src)))
    k_max = max(44, min(n_src, k_max))
    print(f"[*] {os.path.basename(src_path)}: non_exp={non_exp/1e9:.2f}G exp/k={(exp/n_src)/1e6:.2f}M -> k_max={k_max}/{n_src}", flush=True)
    return k_max


def probe_min_ncmoe(model_path: str, ctx: int, candidates: list[int], max_vram_mib: float = 4350.0, ub: int = 512) -> int:
    for ncmoe in candidates:
        cmd = [
            os.path.join(BIN, "llama-completion.exe"),
            "-m", model_path, "-c", str(ctx), "-ngl", "99", "-fa", "on",
            "-ctk", "q8_0", "-ctv", "q8_0", "-b", "512", "-ub", str(ub), "-fit", "off",
            "-n", "1", "-p", "Hi", "--no-conversation", "--verbose",
        ]
        if ncmoe > 0:
            cmd += ["-ncmoe", str(ncmoe), "--no-op-offload"]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=llama_env(), timeout=180)
        txt = res.stdout + "\n" + res.stderr
        m_off = re.search(r"offloaded\s+(\d+)/(\d+)\s+layers\s+to\s+GPU", txt)
        m_cuda = re.search(r"CUDA0\s+model\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB", txt)
        m_kv = re.findall(r"CUDA0\s+KV\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB", txt)
        m_comp = re.search(r"sched_reserve:\s*CUDA0\s+compute\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB", txt)
        tot = (float(m_cuda.group(1)) if m_cuda else 9999.0) + sum(float(x) for x in m_kv) + (float(m_comp.group(1)) if m_comp else 0.0)
        ok = (res.returncode == 0 and bool(m_off and m_off.group(1) == m_off.group(2)) and tot <= max_vram_mib)
        print(f"  [Probe ncmoe={ncmoe:2d} c={ctx}] rc={res.returncode} cuda_est={tot:.1f} MiB ok={ok}", flush=True)
        if ok:
            return ncmoe
    return candidates[-1]


def run_ppl(model_path: str, ncmoe: int, chunks: int = 20) -> tuple[float, float]:
    cmd = [os.path.join(BIN, "llama-perplexity.exe"), "-m", model_path, "-f", WT_TXT, "-c", "512", "-b", "512", "-ub", "512", "-ngl", "99", "-fa", "on", "-t", "6", "-C", "0x555", "--prio", "2", "--poll", "50", "--chunks", str(chunks)]
    if ncmoe > 0:
        cmd += ["-ncmoe", str(ncmoe), "--no-op-offload", "-lm", "none"]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=llama_env(), timeout=900)
    out = res.stdout + "\n" + res.stderr
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([\d.]+)\s*\+/-\s*([\d.]+)", out)
    if not m:
        raise RuntimeError(f"PPL failed: {out[-600:]}")
    return float(m.group(1)), float(m.group(2))


def main():
    if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS"):
        try:
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", default="UD-Q2_K_XL", help="UD-Q2_K_XL or UD-IQ2_XXS")
    ap.add_argument("--expected-bytes", type=int, default=0)
    ap.add_argument("--chunks", type=int, default=40)
    ap.add_argument("--skip-full", action="store_true")
    ap.add_argument("--keep-source", action="store_true")
    args = ap.parse_args()

    q = args.quant
    src_path = os.path.join(SRC_DIR, f"Inkling-2-Mini-{q}.gguf")
    im_path = os.path.join(SRC_DIR, f"imatrix_{q}_tech_agent.gguf")
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    while not (os.path.exists(src_path) and (args.expected_bytes == 0 or os.path.getsize(src_path) == args.expected_bytes)):
        time.sleep(15)

    k_target = compute_max_k_under_budget(src_path)
    emit_banner(f"INKLING-2-MINI SUB-8GB PARETO START | {q} ({k_target}/128 exp)")
    acquire_gpu_lock(f"inkling2_ta_{q}")
    try:
        if not (os.path.exists(im_path) and os.path.getsize(im_path) > 40_000_000):
            emit_info("IMATRIX", f"Collecting {args.chunks}-chunk Pure-English TechAgent imatrix for {q} -> {os.path.basename(im_path)}", C_YELLOW)
            im_nc = probe_min_ncmoe(src_path, ctx=512, candidates=[10, 12, 14, 16, 17, 18, 19, 20, 22, 24], max_vram_mib=4350.0, ub=512)
            log_p = os.path.join(LOG_DIR, f"inkling2_{q}_tech_agent_imatrix.log")
            im_cmd = [
                os.path.join(BIN, "llama-imatrix.exe"), "-m", src_path, "-f", TECH_CORPUS,
                "-o", im_path, "--output-format", "gguf", "-ngl", "99",
                "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--parse-special",
                "-c", "512", "-b", "512", "-ub", "512", "-fit", "off", "-t", "6", "-C", "0x555", "--prio", "2", "--poll", "50", "--no-ppl", "--chunks", str(args.chunks),
            ]
            if im_nc > 0:
                im_cmd += ["-ncmoe", str(im_nc), "--no-op-offload", "-lm", "none"]
            with open(log_p, "w", encoding="utf-8") as lf:
                subprocess.run(im_cmd, stdout=lf, stderr=subprocess.STDOUT, env=llama_env(), check=True, timeout=4500)
            emit_info("IMATRIX", f"Completed {q} imatrix ({os.path.getsize(im_path):,} B)", C_GREEN)

        betas = [("b033", "1/3"), ("b050", "0.5"), ("b100", "1.0")]
        maps = {}
        for tag, bstr in betas:
            mp = os.path.join(ENG_DIR, f"inkling2_map_{q}_{k_target}exp_ta_{tag}.json")
            subprocess.run([
                sys.executable, os.path.join(ENG_DIR, "maple_profile_inkling2.py"),
                "--imatrix", im_path, "--output", mp, "--target-experts", str(k_target), "--beta", bstr,
            ], check=True)
            maps[tag] = mp

        cand_gguf = os.path.join(OUT_DIR, f"_cand_{q}_ta.gguf")
        ncmoe = None
        bake_rows = {}
        for tag, bstr in betas:
            emit_banner(f"BAKEOFF INKLING {q} {k_target}exp ({tag}, beta={bstr})")
            if os.path.exists(cand_gguf):
                os.remove(cand_gguf)
            subprocess.run([
                sys.executable, os.path.join(ENG_DIR, "maple_build_inkling2.py"),
                "--source", src_path, "--map", maps[tag], "--output", cand_gguf,
                "--source-experts", "128", "--target-experts", str(k_target),
            ], check=True)
            sz = os.path.getsize(cand_gguf)
            if sz >= 7_990_000_000:
                os.remove(cand_gguf)
                k_target -= 1
                maps = {}
                for t2, b2 in betas:
                    mp2 = os.path.join(ENG_DIR, f"inkling2_map_{q}_{k_target}exp_ta_{t2}.json")
                    subprocess.run([sys.executable, os.path.join(ENG_DIR, "maple_profile_inkling2.py"), "--imatrix", im_path, "--output", mp2, "--target-experts", str(k_target), "--beta", b2], check=True)
                    maps[t2] = mp2
                subprocess.run([sys.executable, os.path.join(ENG_DIR, "maple_build_inkling2.py"), "--source", src_path, "--map", maps[tag], "--output", cand_gguf, "--source-experts", "128", "--target-experts", str(k_target)], check=True)
                sz = os.path.getsize(cand_gguf)

            if ncmoe is None:
                ncmoe = probe_min_ncmoe(cand_gguf, ctx=8192, candidates=[0, 6, 8, 10, 12, 14, 16, 18])

            emit_info("SLICE", f"Built {k_target}exp {q} {tag} ({sz/1e9:.4f} GB, ncmoe={ncmoe}); running WT2 PPL(20ch)...", C_CYAN)
            ppl20, se20 = run_ppl(cand_gguf, ncmoe=ncmoe, chunks=20)
            emit_info("PPL", f"Inkling {q} {k_target}exp {tag}: WT2 PPL(20ch) = {ppl20:.2f} +/- {se20:.2f}", C_GREEN)
            dev_json = os.path.join(LOG_DIR, f"bakeoff_ta_{q}_{k_target}exp_{tag}.json")
            subprocess.run([
                sys.executable, os.path.join(ENG_DIR, "benchmark_inkling2.py"),
                "--model", cand_gguf, "--out-json", dev_json, "--port", "8097", "--ctx", "8192",
                "--ncmoe", str(ncmoe), "--ctk", "q8_0", "--ctv", "q8_0", "--max-tokens", "1024",
                "--reasoning-effort", "low", "--reasoning-budget", "384",
                "--suites", "humaneval,gsm8k", "--limit-he", "30", "--limit-gsm", "30",
            ], check=True)
            res_dev = json.load(open(dev_json, encoding="utf-8"))

            ta_json = os.path.join(LOG_DIR, f"bakeoff_ta_{q}_{k_target}exp_{tag}_agent20.json")
            cmd_srv = [
                os.path.join(BIN, "llama-server.exe"), "-m", cand_gguf, "--host", "127.0.0.1", "--port", "8097",
                "-c", "8192", "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-b", "512", "-ub", "256", "-np", "1", "-t", "6", "-bs", "--poll", "50", "--prio", "2", "--jinja",
                "--chat-template-kwargs", json.dumps({"reasoning_effort": "low"}), "--reasoning-budget", "384",
            ]
            if ncmoe > 0:
                cmd_srv += ["-ncmoe", str(ncmoe), "--no-op-offload", "-lm", "none"]
            lf = open(ta_json + ".server.log", "w", encoding="utf-8")
            proc = subprocess.Popen(cmd_srv, stdout=lf, stderr=subprocess.STDOUT, env=llama_env())
            apply_zen4_process_tuning(proc, is_hybrid_ncmoe=(ncmoe > 0))
            try:
                t0 = time.time()
                while time.time() - t0 < 240:
                    try:
                        with urllib.request.urlopen("http://127.0.0.1:8097/health", timeout=2) as r:
                            if json.loads(r.read().decode()).get("status") == "ok":
                                break
                    except Exception:
                        pass
                    time.sleep(2)
                subprocess.run([sys.executable, "-u", os.path.join(ENG_DIR, "eval_tech_agent.py"), "--port", "8097", "--max-tokens", "1536", "--out-json", ta_json], check=True)
            finally:
                proc.terminate()
                proc.wait(timeout=15)
                lf.close()
            res_ta = json.load(open(ta_json, encoding="utf-8"))

            he = res_dev["metrics"]["humaneval"]["pass_at_1_pct"]
            gsm = res_dev["metrics"]["gsm8k"]["acc_pct"]
            ta = res_ta["acc_pct"]
            score = 0.40 * ta + 0.35 * he + 0.25 * gsm - 0.50 * max(ppl20 - 15.0, 0.0)
            bake_rows[tag] = {"quant": q, "k_target": k_target, "beta": bstr, "ncmoe": ncmoe, "size_bytes": sz, "ppl_20ch": ppl20, "humaneval_30": he, "gsm8k_30": gsm, "tech_agent_20": ta, "composite_score": round(score, 3)}
            os.remove(cand_gguf)

        best_tag = max(bake_rows.keys(), key=lambda t: bake_rows[t]["composite_score"])
        open(os.path.join(LOG_DIR, f"inkling_ta_bakeoff_{q}.json"), "w", encoding="utf-8").write(json.dumps({"quant": q, "k_target": k_target, "ncmoe": ncmoe, "winner": best_tag, "candidates": bake_rows}, indent=2))
        emit_banner(f"INKLING {q} WINNER: {best_tag} | score={bake_rows[best_tag]['composite_score']}")
        emit_ranking_snapshot(f"Leaderboard after Inkling {q} Bakeoff")

        final_gguf = os.path.join(OUT_DIR, f"Inkling-2-Mini-MAPLE-{k_target}exp-TechAgent-{q}.gguf")
        if os.path.exists(final_gguf):
            os.remove(final_gguf)
        subprocess.run([sys.executable, os.path.join(ENG_DIR, "maple_build_inkling2.py"), "--source", src_path, "--map", maps[best_tag], "--output", final_gguf, "--source-experts", "128", "--target-experts", str(k_target)], check=True)
        if not args.keep_source and os.path.exists(src_path):
            os.remove(src_path)

        if not args.skip_full:
            subprocess.run([
                sys.executable, os.path.join(ENG_DIR, "benchmark_inkling2.py"),
                "--model", final_gguf, "--out-json", os.path.join(LOG_DIR, f"inkling2_maple_{k_target}exp_ta_{q}_full.json"),
                "--port", "8097", "--ctx", "8192", "--ncmoe", str(ncmoe), "--ctk", "q8_0", "--ctv", "q8_0",
                "--max-tokens", "1024", "--reasoning-effort", "low", "--reasoning-budget", "384",
                "--suites", "bench,wikitext2_ppl,humaneval,gsm8k,arc_v1,arc_v2,deepsearchqa,graphwalks",
                "--bench-reps", "10", "--ppl-chunks", "40", "--limit-he", "164", "--limit-gsm", "100",
                "--limit-arc1", "40", "--limit-arc2", "40", "--limit-dsq", "50", "--limit-gw", "25", "--gw-max-chars", "20000",
            ], check=True)
    finally:
        release_gpu_lock()


if __name__ == "__main__":
    main()
