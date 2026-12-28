"""
Parameterized Sub-8 GB (< 7.95 GB) Pure-English TechAgent Pipeline for Qwen4-35B-A3B.

Supports ANY base quant (--quant UD-IQ2_XXS, UD-IQ2_S, UD-IQ2_M, UD-IQ3_XXS) to optimize
the bit-width vs expert-count Pareto frontier under < 7.95 GB (-00001 trunk) paired with the
shared 11.52 GB Engram PLE shard (SHA256-verified identical across Unsloth UD-IQ2*/UD-IQ3*).
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

import gguf
import psutil

sys.path.insert(0, r"E:\maple\engine")
from laptop_kernel_tuning import apply_zen4_process_tuning
from live_stream import emit_banner, emit_info, emit_ranking_snapshot, C_CYAN, C_GREEN, C_YELLOW
sys.path.insert(0, r"E:\qwen4_maple")
from eval_qwen4 import ensure_split2_hardlink, ple_flags, probe_vram_and_ncmoe
from maple_profile_qwen4 import build_qwen4_map, parse_beta
from maple_slice_qwen4 import slice_qwen4_gguf
from run_qwen4_maple import patch_split_tensors_count, run_ppl

BIN_DIR = r"E:\llama-cpp-sm89\build_sm89\bin_custom_sm89"
LOCK_PATH = r"C:\Users\amans\.gemini\antigravity\brain\6a0067ca-8615-42cc-948d-72d2d8f5f3dc\scratch\gpu.lock"
SRC_DIR = r"D:\models\qwen4_source"
MOD_DIR = r"D:\models\qwen4_maple"
PROJ_DIR = r"E:\qwen4_maple"
LOG_DIR = r"E:\qwen4_maple\logs"
EVAL_TA = r"E:\maple\engine\eval_tech_agent.py"
PLE_PATH = os.path.join(MOD_DIR, "Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf")
CORPUS = os.path.join(PROJ_DIR, "calibration_corpus_qwen4_tech_agent_8gb.txt")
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


def llama_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = f"{BIN_DIR};" + env.get("PATH", "")
    env.setdefault("OMP_NUM_THREADS", "4")
    return env


def compute_max_k_under_budget(src_path: str, max_bytes: int = MAX_TARGET_BYTES, n_src: int = 256) -> tuple[int, dict]:
    reader = gguf.GGUFReader(src_path, "r")
    non_exp = 0
    exp = 0
    kept_tensors = 0
    for t in reader.tensors:
        parts = t.name.split(".")
        l_idx = int(parts[1]) if len(parts) > 2 and parts[0] == "blk" and parts[1].isdigit() else None
        if l_idx is not None and l_idx >= 40:
            continue
        kept_tensors += 1
        nb = int(t.n_bytes)
        if ".ffn_" in t.name and "_exps." in t.name:
            exp += nb
        else:
            non_exp += nb
    per_exp = exp / float(n_src)
    overhead = 32_000_000
    k_max = int((max_bytes - non_exp - overhead) // per_exp)
    k_max = max(64, min(n_src, k_max))
    info = {
        "kept_tensors_split1": kept_tensors,
        "non_exp_bytes": non_exp,
        "exp_bytes_total": exp,
        "bytes_per_expert": round(per_exp, 1),
        "k_max": k_max,
        "est_bytes": int(non_exp + overhead + k_max * per_exp),
    }
    print(f"[*] Qwen4 budget math ({os.path.basename(src_path)}): {info}", flush=True)
    return k_max, info


def find_min_ncmoe_safe(model_path: str, ple_path: str, ctx: int, candidates: list[int]) -> int:
    for nc in candidates:
        res = probe_vram_and_ncmoe(
            model_path, ctx=ctx, ncmoe=nc, ple_path=ple_path,
            log_path=os.path.join(LOG_DIR, f"probe_ta_{os.path.basename(model_path)}_c{ctx}_nc{nc}.log"),
        )
        all_off = "41/41" in res.get("offload", "") or "/" in res.get("offload", "")
        print(f"  [Probe nc={nc} ctx={ctx}] ok={res['ok']} est={res['cuda_total_est_mib']} MiB offload={res['offload']}", flush=True)
        if res["ok"] and res["cuda_total_est_mib"] < 4060.0 and all_off:
            return nc
    return candidates[-1]


def collect_tech_agent_imatrix(src_path: str, im_path: str, src_ncmoe: int, chunks: int, log_p: str):
    if os.path.exists(im_path) and os.path.getsize(im_path) > 10_000_000:
        print(f"[=] Reusing cached {im_path} ({os.path.getsize(im_path):,} B)", flush=True)
        return
    cmd = [
        os.path.join(BIN_DIR, "llama-imatrix.exe"),
        "-m", src_path,
        "-f", CORPUS,
        "-o", im_path,
        "--output-format", "gguf",
        "-ngl", "99",
        "-fa", "on",
        "--lazy-mode", "on",
        "-ot", "per_layer_token_embd=CPU",
        "--ple", PLE_PATH,
        "-c", "512",
        "-b", "512",
        "-ub", "512",
        "-t", "6",
        "-C", "0x555",
        "--prio", "2",
        "--poll", "50",
        "--no-ppl",
        "--chunks", str(chunks),
        "--parse-special",
        "-ncmoe", str(src_ncmoe),
    ]
    print(f"[*] Collecting Qwen4 TechAgent {chunks}-chunk imatrix (-ncmoe {src_ncmoe}) -> {log_p}", flush=True)
    t0 = time.time()
    with open(log_p, "w", encoding="utf-8") as lf:
        res = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=llama_env(), timeout=7200)
    if res.returncode != 0:
        tail = open(log_p, encoding="utf-8", errors="replace").read()[-1500:]
        raise RuntimeError(f"llama-imatrix failed rc={res.returncode}:\n{tail}")
    print(f"[+] Saved {im_path} in {time.time()-t0:.1f}s ({os.path.getsize(im_path):,} B)", flush=True)


def run_tech_agent_eval(model_path: str, ncmoe: int, effort: str, out_json: str, port: int = 8099, split_total: int = 882) -> dict:
    split2 = ensure_split2_hardlink(model_path, PLE_PATH)
    if split2:
        patch_split_tensors_count(split2, split_total)
    cmd = [
        os.path.join(BIN_DIR, "llama-server.exe"),
        "-m", model_path, "--host", "127.0.0.1", "--port", str(port),
        "-c", "8192", "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "-b", "512", "-ub", "256", "-np", "1", "-t", "6", "-bs", "--poll", "50", "--prio", "2", "--cache-ram", "0", "-ctxcp", "0", "--jinja",
        "-ncmoe", str(ncmoe),
    ] + ple_flags(PLE_PATH)
    if effort == "off":
        cmd += [
            "--reasoning", "off", "--reasoning-budget", "0",
            "--chat-template-kwargs", json.dumps({"enable_thinking": False, "reasoning_effort": "off"}),
        ]
    else:
        cmd += ["--reasoning-budget", "512", "--chat-template-kwargs", json.dumps({"enable_thinking": True, "reasoning_effort": effort})]

    lf = open(out_json + ".server.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=llama_env())
    apply_zen4_process_tuning(proc, is_hybrid_ncmoe=(ncmoe > 0))
    try:
        t0 = time.time()
        while time.time() - t0 < 240:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited rc={proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if json.loads(r.read().decode()).get("status") == "ok":
                        break
            except Exception:
                pass
            time.sleep(2)
        else:
            raise TimeoutError("Timed out starting Qwen4 server")
        subprocess.run([sys.executable, "-u", EVAL_TA, "--port", str(port), "--max-tokens", "1536" if effort != "off" else "768", "--out-json", out_json], check=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        lf.close()
    return json.load(open(out_json, encoding="utf-8"))


def main():
    if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS"):
        try:
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", default="UD-IQ2_XXS", help="UD-IQ2_XXS, UD-IQ2_S, UD-IQ2_M, UD-IQ3_XXS")
    ap.add_argument("--expected-bytes", type=int, default=0, help="Exact bytes to wait for on source -00001")
    ap.add_argument("--chunks", type=int, default=48)
    ap.add_argument("--effort", default="off", choices=["off", "low"], help="Dev gate reasoning effort")
    ap.add_argument("--skip-full", action="store_true", help="Only run bakeoff + dev gate (for quant comparison)")
    ap.add_argument("--keep-source", action="store_true")
    args = ap.parse_args()

    q = args.quant
    src_path = os.path.join(SRC_DIR, f"Qwen4-35B-A3B-{q}-00001-of-00002.gguf")
    im_path = os.path.join(SRC_DIR, f"qwen4_{q}_tech_agent_imatrix.gguf")
    os.makedirs(SRC_DIR, exist_ok=True)
    os.makedirs(MOD_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    print(f"[*] Waiting for {src_path} (expected_bytes={args.expected_bytes:,})...", flush=True)
    while not (os.path.exists(src_path) and (args.expected_bytes == 0 or os.path.getsize(src_path) == args.expected_bytes)):
        time.sleep(15)
    assert os.path.exists(PLE_PATH), f"Missing shared Engram PLE shard: {PLE_PATH}"

    k_target, budget_info = compute_max_k_under_budget(src_path)
    split_total_tensors = int(budget_info["kept_tensors_split1"]) + 1
    patch_split_tensors_count(PLE_PATH, split_total_tensors)
    ensure_split2_hardlink(src_path, PLE_PATH)

    print(f"[*] Acquiring gpu.lock for {q} k={k_target}...", flush=True)
    acquire_gpu_lock(f"qwen4_ta_{q}")
    try:
        emit_banner(f"QWEN4-35B-A3B SUB-8GB PARETO START | {q} ({k_target}/256 exp, effort={args.effort})")
        src_nc = find_min_ncmoe_safe(src_path, PLE_PATH, ctx=512, candidates=[24, 28, 32, 34, 36, 38, 40])
        emit_info("IMATRIX", f"Collecting Qwen4 {q} {args.chunks}-chunk Pure-English TechAgent imatrix (ncmoe={src_nc})...", C_YELLOW)
        collect_tech_agent_imatrix(
            src_path, im_path, src_nc, args.chunks,
            os.path.join(LOG_DIR, f"qwen4_{q}_tech_agent_imatrix.log"),
        )
        emit_info("IMATRIX", f"Completed Qwen4 {q} imatrix ({os.path.getsize(im_path):,} B)", C_GREEN)

        betas = [("b033", "1/3"), ("b050", "0.5"), ("b100", "1.0")]
        maps = {}
        for tag, bstr in betas:
            mp = os.path.join(PROJ_DIR, f"qwen4_map_{q}_k{k_target}_ta_{tag}.json")
            build_qwen4_map(im_path, mp, target_k=k_target, beta=parse_beta(bstr))
            maps[tag] = mp

        cand_path = os.path.join(MOD_DIR, f"_cand_q4_ta_{q}-00001-of-00002.gguf")
        best_ncmoe = None
        bake_rows = {}

        for tag, bstr in betas:
            emit_banner(f"BAKEOFF QWEN4 {q} {k_target}exp ({tag}, beta={bstr}, effort={args.effort})")
            if os.path.exists(cand_path):
                os.remove(cand_path)
            sz = slice_qwen4_gguf(
                src_path, maps[tag], cand_path,
                target_experts=k_target, strip_mtp=True, strip_ple=False, drop_split_kv=False,
                model_name=f"Qwen4-35B-A3B-MAPLE-{k_target}exp-TechAgent-{q}-{tag}",
            )
            if sz >= 7_990_000_000:
                os.remove(cand_path)
                k_target -= 1
                maps = {}
                for t2, b2 in betas:
                    mp2 = os.path.join(PROJ_DIR, f"qwen4_map_{q}_k{k_target}_ta_{t2}.json")
                    build_qwen4_map(im_path, mp2, target_k=k_target, beta=parse_beta(b2))
                    maps[t2] = mp2
                sz = slice_qwen4_gguf(
                    src_path, maps[tag], cand_path,
                    target_experts=k_target, strip_mtp=True, strip_ple=False, drop_split_kv=False,
                )
            ensure_split2_hardlink(cand_path, PLE_PATH)
            patch_split_tensors_count(cand_path[:-len("-00001-of-00002.gguf")] + "-00002-of-00002.gguf", split_total_tensors)
            if best_ncmoe is None:
                best_ncmoe = find_min_ncmoe_safe(cand_path, PLE_PATH, ctx=8192, candidates=[16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 40])

            emit_info("SLICE", f"Built Qwen4 {q} {k_target}exp {tag} ({sz/1e9:.4f} GB, ncmoe={best_ncmoe}); running WT2 PPL(20ch)...", C_CYAN)
            ppl20, se20 = run_ppl(cand_path, PLE_PATH, ncmoe=best_ncmoe, chunks=20)
            emit_info("PPL", f"Qwen4 {q} {k_target}exp {tag}: WT2 PPL(20ch) = {ppl20:.2f} +/- {se20:.2f}", C_GREEN)
            dev_json = os.path.join(LOG_DIR, f"bakeoff_q4_ta_{q}_k{k_target}_{tag}.json")
            subprocess.run([
                sys.executable, os.path.join(PROJ_DIR, "eval_qwen4.py"),
                "--model", cand_path, "--ple", PLE_PATH, "--out-json", dev_json,
                "--ncmoe", str(best_ncmoe), "--ctx", "8192", "--reasoning-effort", args.effort,
                "--max-tokens", "1536", "--suites", "humaneval,gsm8k", "--limit-he", "30", "--limit-gsm", "30",
            ], check=True)
            res_dev = json.load(open(dev_json, encoding="utf-8"))

            ta_json = os.path.join(LOG_DIR, f"bakeoff_q4_ta_{q}_k{k_target}_{tag}_agent20.json")
            res_ta = run_tech_agent_eval(cand_path, best_ncmoe, args.effort, ta_json, split_total=split_total_tensors)

            he = res_dev["metrics"]["humaneval"]["pass_at_1_pct"]
            gsm = res_dev["metrics"]["gsm8k"]["acc_pct"]
            ta = res_ta["acc_pct"]
            score = 0.40 * ta + 0.35 * he + 0.25 * gsm - 0.50 * max(ppl20 - 9.0, 0.0)
            bake_rows[tag] = {
                "quant": q,
                "k_target": k_target,
                "beta": bstr,
                "ncmoe": best_ncmoe,
                "size_bytes": sz,
                "ppl_20ch": ppl20,
                "ppl_se": se20,
                "humaneval_30": he,
                "gsm8k_30": gsm,
                "tech_agent_20": ta,
                "tech_agent_cats": res_ta["by_category"],
                "composite_score": round(score, 3),
            }
            print(f"[Bakeoff {q} {tag}] nc={best_ncmoe} PPL20={ppl20:.2f} | HE30={he}% | GSM30={gsm}% | TA20={ta}% -> score={score:.2f}", flush=True)
            os.remove(cand_path)

        best_tag = max(bake_rows.keys(), key=lambda t: bake_rows[t]["composite_score"])
        summary = {"quant": q, "k_target": k_target, "ncmoe": best_ncmoe, "effort": args.effort, "winner": best_tag, "candidates": bake_rows}
        open(os.path.join(LOG_DIR, f"qwen4_ta_bakeoff_{q}.json"), "w", encoding="utf-8").write(json.dumps(summary, indent=2))
        print(f"[+] {q} Winner: {best_tag} ({bake_rows[best_tag]})", flush=True)
        emit_banner(f"QWEN4 {q} WINNER: {best_tag} | score={bake_rows[best_tag]['composite_score']}")
        emit_ranking_snapshot(f"Leaderboard after Qwen4 {q} Bakeoff")

        final_gguf = os.path.join(MOD_DIR, f"Qwen4-35B-A3B-MAPLE-{k_target}exp-TechAgent-{q}-00001-of-00002.gguf")
        if os.path.exists(final_gguf):
            os.remove(final_gguf)
        slice_qwen4_gguf(
            src_path, maps[best_tag], final_gguf,
            target_experts=k_target, strip_mtp=True, strip_ple=False, drop_split_kv=False,
            model_name=f"Qwen4-35B-A3B-MAPLE-{k_target}exp-TechAgent-{q}",
        )
        ensure_split2_hardlink(final_gguf, PLE_PATH)
        patch_split_tensors_count(final_gguf[:-len("-00001-of-00002.gguf")] + "-00002-of-00002.gguf", split_total_tensors)
        open(os.path.join(PROJ_DIR, f"qwen4_map_{q}_k{k_target}_ta_winner.json"), "w", encoding="utf-8").write(
            open(maps[best_tag], encoding="utf-8").read()
        )
        if not args.keep_source:
            for p_del in [src_path, im_path]:
                if os.path.exists(p_del):
                    os.remove(p_del)
                    print(f"[del] Deleted {p_del}", flush=True)

        if not args.skip_full:
            full_off = os.path.join(LOG_DIR, f"eval_qwen4_ta_{q}_k{k_target}_off.json")
            subprocess.run([
                sys.executable, os.path.join(PROJ_DIR, "eval_qwen4.py"),
                "--model", final_gguf, "--ple", PLE_PATH, "--out-json", full_off,
                "--ncmoe", str(best_ncmoe), "--ctx", "8192", "--reasoning-effort", "off",
                "--suites", "vram,bench,wikitext2_ppl,tool_probe,mmlu,arc_c,mmlu_pro,humaneval,gsm8k",
                "--limit-he", "164", "--limit-gsm", "100",
            ], check=True)
            run_tech_agent_eval(final_gguf, best_ncmoe, "off", os.path.join(LOG_DIR, f"qwen4_ta_{q}_k{k_target}_agent20_off.json"), split_total=split_total_tensors)

            full_low = os.path.join(LOG_DIR, f"eval_qwen4_ta_{q}_k{k_target}_low.json")
            subprocess.run([
                sys.executable, os.path.join(PROJ_DIR, "eval_qwen4.py"),
                "--model", final_gguf, "--ple", PLE_PATH, "--out-json", full_low,
                "--ncmoe", str(best_ncmoe), "--ctx", "8192", "--reasoning-effort", "low",
                "--max-tokens", "1536", "--suites", "humaneval,gsm8k", "--limit-he", "50", "--limit-gsm", "50",
            ], check=True)
            run_tech_agent_eval(final_gguf, best_ncmoe, "low", os.path.join(LOG_DIR, f"qwen4_ta_{q}_k{k_target}_agent20_low.json"), split_total=split_total_tensors)
        print(f"[+] DONE {q}: {final_gguf}", flush=True)
    finally:
        release_gpu_lock()
        print("[*] Released gpu.lock!", flush=True)


if __name__ == "__main__":
    main()
