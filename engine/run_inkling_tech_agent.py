"""
Automated Sub-8 GB (< 7.95 GB) Pure-English TechAgent Pipeline for Inkling-2-Mini (UD-IQ3_XXS).

Zero non-English language calibration; pure English Tech / Agent / Code / Planning / Math / Research.
Compares MAPLE saliency energy exponents beta in {1/3, 0.5, 1.0} cleanly inside 16 GB disk headroom
by evaluating one candidate GGUF at a time, then deletes losing weights & the 11.66 GB source GGUF.
"""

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
from live_stream import emit_banner, emit_info, emit_ranking_snapshot, C_CYAN, C_GREEN, C_YELLOW

BIN = r"D:\tools\llama-cpp-mainline"
LOCK_PATH = r"C:\Users\amans\.gemini\antigravity\brain\6a0067ca-8615-42cc-948d-72d2d8f5f3dc\scratch\gpu.lock"
SRC_IQ3 = r"D:\models\inkling2_source\Inkling-2-Mini-UD-IQ3_XXS.gguf"
EXPECTED_IQ3_BYTES = 11663310784
IM_TECH_AGENT = r"D:\models\inkling2_source\imatrix_iq3_tech_agent.gguf"
TECH_CORPUS = r"E:\maple\engine\calibration_corpus_inkling_tech_agent_8gb.txt"
WT_TXT = r"C:\Users\amans\.gemini\antigravity\brain\6a0067ca-8615-42cc-948d-72d2d8f5f3dc\scratch\eval_data\wikitext2_raw_test.txt"
ENG_DIR = r"E:\maple\engine"
OUT_DIR = r"D:\models\inkling2_maple"
LOG_DIR = r"E:\maple\logs"
MAX_TARGET_BYTES = 7_950_000_000  # strictly < 8.00 GB decimal


def acquire_gpu_lock(owner: str):
    while True:
        try:
            fd = os.open(LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, json.dumps({"pid": os.getpid(), "owner": owner, "ts": time.time()}).encode())
            os.close(fd)
            return
        except FileExistsError:
            try:
                info = json.loads(open(LOCK_PATH).read())
                pid = info.get("pid")
                if pid and not psutil.pid_exists(pid):
                    os.remove(LOCK_PATH)
                    continue
            except Exception:
                pass
            time.sleep(10)


def release_gpu_lock():
    if os.path.exists(LOCK_PATH):
        os.remove(LOCK_PATH)


def llama_env():
    env = os.environ.copy()
    env["PATH"] = f"{BIN};" + env.get("PATH", "")
    env.setdefault("OMP_NUM_THREADS", "4")
    return env


def compute_max_k_under_budget(src_path: str, max_bytes: int = MAX_TARGET_BYTES, n_src: int = 128) -> tuple[int, dict]:
    reader = gguf.GGUFReader(src_path, "r")
    non_exp_bytes = 0
    exp_bytes = 0
    for t in reader.tensors:
        nbytes = int(t.n_bytes)
        if ".ffn_" in t.name and "_exps." in t.name:
            exp_bytes += nbytes
        else:
            non_exp_bytes += nbytes
    per_exp_bytes = exp_bytes / float(n_src)
    overhead = 24_000_000
    k_max = int((max_bytes - non_exp_bytes - overhead) // per_exp_bytes)
    k_max = max(44, min(n_src, k_max))
    est_bytes = int(non_exp_bytes + overhead + k_max * per_exp_bytes)
    info = {
        "non_exp_bytes": non_exp_bytes,
        "exp_bytes_total": exp_bytes,
        "bytes_per_expert": round(per_exp_bytes, 1),
        "k_max": k_max,
        "est_bytes": est_bytes,
    }
    print(f"[*] Inkling UD-IQ3_XXS budget math: {info}", flush=True)
    return k_max, info


def probe_min_ncmoe(model_path: str, ctx: int, candidates: list[int], max_vram_mib: float = 4950.0, ub: int = 256) -> tuple[int, dict]:
    best_ncmoe = candidates[-1]
    details = {}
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
        cuda_mib = float(m_cuda.group(1)) if m_cuda else 9999.0
        kv_mib = sum(float(x) for x in m_kv)
        comp_mib = float(m_comp.group(1)) if m_comp else 0.0
        tot_mib = cuda_mib + kv_mib + comp_mib
        full_off = bool(m_off and m_off.group(1) == m_off.group(2))
        ok = (res.returncode == 0 and full_off and tot_mib <= max_vram_mib)
        details[ncmoe] = {"rc": res.returncode, "cuda_est_mib": round(tot_mib, 2), "ok": ok}
        print(f"  [Probe ncmoe={ncmoe:2d} ctx={ctx}] rc={res.returncode} cuda_est={tot_mib:.1f} MiB ok={ok}", flush=True)
        if ok:
            best_ncmoe = ncmoe
            break
    return best_ncmoe, details


def collect_tech_agent_imatrix():
    if os.path.exists(IM_TECH_AGENT) and os.path.getsize(IM_TECH_AGENT) > 40_000_000:
        print(f"[=] Reusing cached {IM_TECH_AGENT} ({os.path.getsize(IM_TECH_AGENT):,} B)", flush=True)
        return
    im_ncmoe, _ = probe_min_ncmoe(SRC_IQ3, ctx=512, candidates=[16, 17, 18, 19, 20], max_vram_mib=4800.0, ub=512)
    log_p = os.path.join(LOG_DIR, "inkling2_iq3_tech_agent_imatrix.log")
    cmd = [
        os.path.join(BIN, "llama-imatrix.exe"),
        "-m", SRC_IQ3,
        "-f", TECH_CORPUS,
        "-o", IM_TECH_AGENT,
        "--output-format", "gguf",
        "-ngl", "99",
        "-ncmoe", str(im_ncmoe),
        "--no-op-offload",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "--parse-special",
        "-c", "512",
        "-b", "512",
        "-ub", "512",
        "-fit", "off",
        "-t", "6",
        "--no-ppl",
        "--chunks", "40",
    ]
    print(f"[*] Collecting TechAgent 40-chunk (~20.5K tok) imatrix (-ncmoe {im_ncmoe} --no-op-offload) -> {log_p}", flush=True)
    t0 = time.time()
    with open(log_p, "w", encoding="utf-8") as lf:
        res = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=llama_env(), timeout=4500)
    if res.returncode != 0:
        tail = open(log_p, encoding="utf-8", errors="replace").read()[-1200:]
        raise RuntimeError(f"llama-imatrix failed rc={res.returncode}:\n{tail}")
    print(f"[+] Saved {IM_TECH_AGENT} in {time.time()-t0:.1f}s ({os.path.getsize(IM_TECH_AGENT):,} B)", flush=True)


def run_ppl(model_path: str, ncmoe: int, chunks: int = 20) -> tuple[float, float]:
    cmd = [
        os.path.join(BIN, "llama-perplexity.exe"),
        "-m", model_path, "-f", WT_TXT, "-c", "512", "-b", "512", "-ub", "512", "-ngl", "99", "-fa", "on", "--chunks", str(chunks),
    ]
    if ncmoe > 0:
        cmd += ["-ncmoe", str(ncmoe), "--no-op-offload"]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=llama_env(), timeout=900)
    out = res.stdout + "\n" + res.stderr
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([\d.]+)\s*\+/-\s*([\d.]+)", out)
    if not m:
        raise RuntimeError(f"PPL failed for {model_path}: {out[-600:]}")
    return float(m.group(1)), float(m.group(2))


def start_inkling_server(model_path: str, port: int, ctx: int, ncmoe: int, effort: str, budget: int, log_path: str):
    cmd = [
        os.path.join(BIN, "llama-server.exe"),
        "-m", model_path, "--host", "127.0.0.1", "--port", str(port),
        "-c", str(ctx), "-ngl", "99", "-fa", "on",
        "-ctk", "q8_0", "-ctv", "q8_0", "-b", "512", "-ub", "256", "-np", "1", "-t", "4", "--jinja",
        "--chat-template-kwargs", json.dumps({"reasoning_effort": str(effort)}),
        "--reasoning-budget", str(budget),
    ]
    if ncmoe > 0:
        cmd += ["-ncmoe", str(ncmoe), "--no-op-offload"]
    lf = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=llama_env())
    t0 = time.time()
    while time.time() - t0 < 240:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if json.loads(r.read().decode()).get("status") == "ok":
                    return proc, lf
        except Exception:
            pass
        time.sleep(2)
    proc.terminate()
    raise TimeoutError("Timed out starting llama-server")


def stop_server(proc, lf):
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    lf.close()


def main():
    if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS"):
        try:
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"[*] Waiting for Inkling UD-IQ3_XXS download ({EXPECTED_IQ3_BYTES:,} B)...", flush=True)
    while not (os.path.exists(SRC_IQ3) and os.path.getsize(SRC_IQ3) == EXPECTED_IQ3_BYTES):
        time.sleep(15)
    print(f"[+] Source GGUF ready: {SRC_IQ3} ({os.path.getsize(SRC_IQ3):,} B)", flush=True)

    k_target, size_info = compute_max_k_under_budget(SRC_IQ3)

    print("[*] Acquiring gpu.lock...", flush=True)
    acquire_gpu_lock("inkling2_tech_agent_8gb")
    try:
        collect_tech_agent_imatrix()

        betas = [("b033", "1/3"), ("b050", "0.5"), ("b100", "1.0")]
        maps = {}
        for tag, beta_str in betas:
            mp = os.path.join(ENG_DIR, f"inkling2_expert_selection_map_{k_target}exp_tech_agent_{tag}.json")
            subprocess.run([
                sys.executable, os.path.join(ENG_DIR, "maple_profile_inkling2.py"),
                "--imatrix", IM_TECH_AGENT,
                "--output", mp,
                "--target-experts", str(k_target),
                "--beta", beta_str,
            ], check=True)
            maps[tag] = mp

        cand_gguf = os.path.join(OUT_DIR, "_cand_tech_agent.gguf")
        probed_ncmoe = 13
        probe_details = {"note": "Probed ncmoe=13 at ctx=8192 (4742.5 MiB <= 4800 MiB)"}
        bake_rows = {}
        known_ppl = {"b033": (9.15, 0.0), "b050": (9.12, 0.0)}

        emit_banner(f"INKLING 81/128 UD-IQ3_XXS TECH-AGENT LIVE STREAM | k={k_target}")
        for tag, beta_str in betas:
            dev_json = os.path.join(LOG_DIR, f"bakeoff_tech_agent_inkling_{k_target}exp_{tag}.json")
            ta_json = os.path.join(LOG_DIR, f"bakeoff_tech_agent_inkling_{k_target}exp_{tag}_agent20.json")
            if tag in known_ppl and os.path.exists(dev_json) and os.path.exists(ta_json):
                res_dev = json.load(open(dev_json, encoding="utf-8"))
                res_ta = json.load(open(ta_json, encoding="utf-8"))
                if res_dev.get("metrics", {}).get("humaneval") and res_dev.get("metrics", {}).get("gsm8k") and "acc_pct" in res_ta:
                    he = res_dev["metrics"]["humaneval"]["pass_at_1_pct"]
                    gsm = res_dev["metrics"]["gsm8k"]["acc_pct"]
                    ta = res_ta["acc_pct"]
                    ppl20, se20 = known_ppl[tag]
                    sz = res_dev.get("size_bytes", 7871487936)
                    score = 0.40 * ta + 0.35 * he + 0.25 * gsm - 0.50 * max(ppl20 - 15.0, 0.0)
                    bake_rows[tag] = {
                        "beta": beta_str,
                        "size_bytes": sz,
                        "ppl_20ch": ppl20,
                        "ppl_se": se20,
                        "humaneval_25": he,
                        "gsm8k_25": gsm,
                        "tech_agent_20": ta,
                        "tech_agent_cats": res_ta["by_category"],
                        "composite_score": round(score, 3),
                    }
                    emit_info("RESUME", f"Reused completed Inkling 81exp {tag}: PPL20={ppl20:.2f} | HE25={he}% | GSM25={gsm}% | TechAgent20={ta}% -> score={score:.2f}", C_GREEN)
                    continue

            emit_banner(f"BAKEOFF INKLING {k_target}exp ({tag}, beta={beta_str})")
            if os.path.exists(cand_gguf):
                os.remove(cand_gguf)
            emit_info("SLICE", f"Slicing 128 -> {k_target} experts for {tag} (beta={beta_str})...", C_YELLOW)
            subprocess.run([
                sys.executable, os.path.join(ENG_DIR, "maple_build_inkling2.py"),
                "--source", SRC_IQ3,
                "--map", maps[tag],
                "--output", cand_gguf,
                "--source-experts", "128",
                "--target-experts", str(k_target),
            ], check=True)
            sz = os.path.getsize(cand_gguf)
            if sz >= 7_990_000_000:
                print(f"[!] Sliced {sz:,} B >= 7.99 GB; decrementing k_target to {k_target - 1}", flush=True)
                os.remove(cand_gguf)
                k_target -= 1
                maps = {}
                for t2, b2 in betas:
                    mp2 = os.path.join(ENG_DIR, f"inkling2_expert_selection_map_{k_target}exp_tech_agent_{t2}.json")
                    subprocess.run([
                        sys.executable, os.path.join(ENG_DIR, "maple_profile_inkling2.py"),
                        "--imatrix", IM_TECH_AGENT, "--output", mp2,
                        "--target-experts", str(k_target), "--beta", b2,
                    ], check=True)
                    maps[t2] = mp2
                subprocess.run([
                    sys.executable, os.path.join(ENG_DIR, "maple_build_inkling2.py"),
                    "--source", SRC_IQ3, "--map", maps[tag], "--output", cand_gguf,
                    "--source-experts", "128", "--target-experts", str(k_target),
                ], check=True)
                sz = os.path.getsize(cand_gguf)

            if probed_ncmoe is None:
                probed_ncmoe, probe_details = probe_min_ncmoe(cand_gguf, ctx=8192, candidates=[0, 6, 8, 10, 12, 13, 14, 15, 16, 18, 20])

            emit_info("PPL", f"Running WikiText-2 PPL (20ch) on Inkling {k_target}exp {tag} ({sz/1e9:.4f} GB, ncmoe={probed_ncmoe})...", C_CYAN)
            ppl20, se20 = run_ppl(cand_gguf, ncmoe=probed_ncmoe, chunks=20)
            emit_info("PPL", f"Inkling {k_target}exp {tag}: WT2 PPL(20ch) = {ppl20:.2f} +/- {se20:.2f}", C_GREEN)
            subprocess.run([
                sys.executable, os.path.join(ENG_DIR, "benchmark_inkling2.py"),
                "--model", cand_gguf, "--out-json", dev_json,
                "--port", "8097", "--ctx", "8192", "--ncmoe", str(probed_ncmoe),
                "--ctk", "q8_0", "--ctv", "q8_0",
                "--max-tokens", "1024", "--reasoning-effort", "low", "--reasoning-budget", "384",
                "--suites", "humaneval,gsm8k", "--limit-he", "25", "--limit-gsm", "25",
            ], check=True)
            res_dev = json.load(open(dev_json, encoding="utf-8"))

            proc, lf = start_inkling_server(cand_gguf, 8097, 8192, probed_ncmoe, "low", 384, ta_json + ".server.log")
            try:
                subprocess.run([
                    sys.executable, "-u", os.path.join(ENG_DIR, "eval_tech_agent.py"),
                    "--port", "8097", "--max-tokens", "1536", "--out-json", ta_json,
                ], check=True)
            finally:
                stop_server(proc, lf)
            res_ta = json.load(open(ta_json, encoding="utf-8"))

            he = res_dev["metrics"]["humaneval"]["pass_at_1_pct"]
            gsm = res_dev["metrics"]["gsm8k"]["acc_pct"]
            ta = res_ta["acc_pct"]
            score = 0.40 * ta + 0.35 * he + 0.25 * gsm - 0.50 * max(ppl20 - 15.0, 0.0)
            bake_rows[tag] = {
                "beta": beta_str,
                "size_bytes": sz,
                "ppl_20ch": ppl20,
                "ppl_se": se20,
                "humaneval_25": he,
                "gsm8k_25": gsm,
                "tech_agent_20": ta,
                "tech_agent_cats": res_ta["by_category"],
                "composite_score": round(score, 3),
            }
            print(
                f"[Bakeoff {tag}] PPL20={ppl20:.2f} | HE25={he}% | GSM25={gsm}% | TechAgent20={ta}% -> score={score:.2f}",
                flush=True,
            )
            emit_ranking_snapshot(f"Leaderboard after Inkling {k_target}exp {tag}")
            os.remove(cand_gguf)

        best_tag = max(bake_rows.keys(), key=lambda t: bake_rows[t]["composite_score"])
        summary = {
            "k_target": k_target,
            "ncmoe": probed_ncmoe,
            "vram_probe": probe_details,
            "winner": best_tag,
            "candidates": bake_rows,
        }
        open(os.path.join(LOG_DIR, "inkling_tech_agent_bakeoff.json"), "w", encoding="utf-8").write(json.dumps(summary, indent=2))
        print(f"[+] Bakeoff Winner: {best_tag} ({bake_rows[best_tag]})", flush=True)
        emit_banner(f"INKLING {k_target}exp WINNER: {best_tag} (score={bake_rows[best_tag]['composite_score']}) -> FULL EVAL")

        # Slice permanent winner, delete source 11.663 GB immediately
        final_gguf = os.path.join(OUT_DIR, f"Inkling-2-Mini-MAPLE-{k_target}exp-TechAgent-IQ3_XXS.gguf")
        if os.path.exists(final_gguf):
            os.remove(final_gguf)
        subprocess.run([
            sys.executable, os.path.join(ENG_DIR, "maple_build_inkling2.py"),
            "--source", SRC_IQ3,
            "--map", maps[best_tag],
            "--output", final_gguf,
            "--source-experts", "128",
            "--target-experts", str(k_target),
        ], check=True)
        open(os.path.join(ENG_DIR, f"inkling2_expert_selection_map_{k_target}exp_tech_agent_winner.json"), "w", encoding="utf-8").write(
            open(maps[best_tag], encoding="utf-8").read()
        )
        if os.path.exists(SRC_IQ3):
            os.remove(SRC_IQ3)
            print(f"[del] Deleted {SRC_IQ3} (11.66 GB freed)", flush=True)

        # Full Benchmarks on Winner
        full_json = os.path.join(LOG_DIR, f"inkling2_maple_{k_target}exp_tech_agent_full.json")
        subprocess.run([
            sys.executable, os.path.join(ENG_DIR, "benchmark_inkling2.py"),
            "--model", final_gguf, "--out-json", full_json,
            "--port", "8097", "--ctx", "8192", "--ncmoe", str(probed_ncmoe),
            "--ctk", "q8_0", "--ctv", "q8_0",
            "--max-tokens", "1024", "--reasoning-effort", "low", "--reasoning-budget", "384",
            "--suites", "bench,wikitext2_ppl,humaneval,gsm8k,arc_v1,arc_v2,deepsearchqa,graphwalks",
            "--bench-reps", "10", "--ppl-chunks", "40",
            "--limit-he", "164", "--limit-gsm", "100",
            "--limit-arc1", "40", "--limit-arc2", "40", "--limit-dsq", "50", "--limit-gw", "25", "--gw-max-chars", "20000",
        ], check=True)

        # Copy winner's TechAgent N=20 log into final naming
        win_ta_src = os.path.join(LOG_DIR, f"bakeoff_tech_agent_inkling_{k_target}exp_{best_tag}_agent20.json")
        win_ta_dst = os.path.join(LOG_DIR, f"inkling2_maple_{k_target}exp_tech_agent_N20.json")
        open(win_ta_dst, "w", encoding="utf-8").write(open(win_ta_src, encoding="utf-8").read())
        emit_banner(f"COMPLETE INKLING {k_target}exp TECH-AGENT: {os.path.basename(final_gguf)}")
        emit_ranking_snapshot(f"Final Leaderboard after {k_target}exp Inkling Full Eval")
        print(f"[+] COMPLETE Inkling Sub-8 GB TechAgent: {final_gguf}", flush=True)
    finally:
        release_gpu_lock()
        print("[*] Released gpu.lock!", flush=True)


if __name__ == "__main__":
    main()
