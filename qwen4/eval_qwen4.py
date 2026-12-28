"""
Broad General-Purpose Evaluation Suite for Qwen4-35B-A3B & MAPLE-Qwen4-35B-A3B.

Runs on llama.cpp b13004+ (qwen4exp architecture) under shared gpu_mutex.py coordination:
  - System throughput & VRAM probe (llama-bench, llama-completion --verbose)
  - WikiText-2 Perplexity (llama-perplexity)
  - HumanEval (0-shot Python sandboxed execution)
  - GSM8K (multi-step math exact match)
  - MMLU (stratified across all 57 subjects)
  - MMLU-Pro (stratified across all 14 disciplines, 10-way)
  - ARC-Challenge (scientific reasoning)
  - MGSM (multilingual math across de, es, fr, ja, zh)
  - Tool Calling & Structured JSON compliance probe

Supports optional --ple <engram_file> (with --lazy-mode on -ot per_layer_token_embd=CPU)
and --ncmoe N for >5 GB models on 6 GB GPUs.
"""

import argparse
import ctypes
import json
import math
import multiprocessing
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "1")
try:
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:
    pass
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict

sys.path.insert(0, r"E:\maple\engine")
from laptop_kernel_tuning import apply_zen4_process_tuning
from live_stream import emit_banner, emit_ranking_snapshot, log_grade_and_rank, stream_chat_completion

_LIVE_HINT = os.path.basename(next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--out-json" and i + 1 < len(sys.argv)), "Qwen4-35B-A3B")).replace(".json", "")
from typing import Any

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, r"E:\maple\paper")
from gpu_mutex import gpu_lock

BIN_DIR = r"E:\llama-cpp-sm89\build_sm89\bin_custom_sm89"
OLD_DATA_DIR = r"C:\Users\amans\.gemini\antigravity\brain\6a0067ca-8615-42cc-948d-72d2d8f5f3dc\scratch\eval_data"
NEW_DATA_DIR = r"E:\qwen4_maple\data"


def llama_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = f"{BIN_DIR};" + env.get("PATH", "")
    return env


def query_nvidia_smi() -> dict[str, Any]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    return {
        "gpu_name": parts[0],
        "mem_total_mib": int(float(parts[1])),
        "mem_used_mib": int(float(parts[2])),
        "mem_free_mib": int(float(parts[3])),
    }


def check_clean_vram(max_idle_mib: int = 1300) -> dict[str, Any]:
    tel = query_nvidia_smi()
    if tel["mem_used_mib"] > max_idle_mib:
        raise RuntimeError(
            f"GPU VRAM not idle before eval: {tel['mem_used_mib']} MiB used ({tel['mem_free_mib']} MiB free)"
        )
    return tel


def bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 42) -> list[float]:
    if not vals:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals, dtype=np.float64)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.sort(arr[idx].mean(axis=1))
    return [round(float(means[int(0.025 * n_boot)] * 100.0), 2), round(float(means[int(0.975 * n_boot)] * 100.0), 2)]


def ple_flags(ple_path: str | None) -> list[str]:
    flags = ["--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU"]
    if ple_path:
        flags += ["--ple", ple_path]
    return flags


def probe_vram_and_ncmoe(model_path: str, ctx: int, ncmoe: int, ple_path: str | None, log_path: str) -> dict[str, Any]:
    check_clean_vram()
    cmd = [
        os.path.join(BIN_DIR, "llama-completion.exe"),
        "-m", model_path,
        "-c", str(ctx),
        "-ngl", "99",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-ub", "256",
        "-fit", "off",
        "-n", "1",
        "-p", "Hello",
        "--no-conversation",
        "--verbose",
    ] + ple_flags(ple_path)
    if ncmoe > 0:
        cmd += ["-ncmoe", str(ncmoe)]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=llama_env(), timeout=180)
    txt = res.stdout + "\n" + res.stderr
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(txt)
    m_off = re.search(r"offloaded\s+(\d+)/(\d+)\s+layers\s+to\s+GPU", txt)
    m_cuda = re.search(r"CUDA0\s+model\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB", txt)
    m_kv = re.findall(r"CUDA0\s+KV\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB", txt)
    m_comp = re.search(r"sched_reserve:\s*CUDA0\s+compute\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB", txt)
    m_cpu_host = re.findall(r"CPU(?:_Mapped|_REPACK)?\s+model\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB", txt)
    cuda_mib = float(m_cuda.group(1)) if m_cuda else 0.0
    kv_mib = sum(float(x) for x in m_kv)
    comp_mib = float(m_comp.group(1)) if m_comp else 0.0
    cpu_mib = sum(float(x) for x in m_cpu_host)
    return {
        "rc": res.returncode,
        "ncmoe": ncmoe,
        "ctx": ctx,
        "offload": m_off.group(0) if m_off else "unknown",
        "cuda_model_mib": round(cuda_mib, 2),
        "cuda_kv_mib": round(kv_mib, 2),
        "cuda_compute_mib": round(comp_mib, 2),
        "cuda_total_est_mib": round(cuda_mib + kv_mib + comp_mib, 2),
        "cpu_buffer_mib": round(cpu_mib, 2),
        "ok": res.returncode == 0,
    }


def ensure_split2_hardlink(model_path: str, ple_path: str | None) -> str | None:
    if not ple_path or not model_path.endswith("-00001-of-00002.gguf"):
        return None
    split2 = model_path[:-len("-00001-of-00002.gguf")] + "-00002-of-00002.gguf"
    if os.path.exists(split2):
        return split2
    try:
        os.link(ple_path, split2)
        print(f"[link] Created NTFS hardlink {split2} -> {ple_path}", flush=True)
        return split2
    except OSError:
        return None


def run_llama_bench(model_path: str, ngl: int, ncmoe: int, reps: int, ple_path: str | None) -> list[dict[str, Any]]:
    check_clean_vram()
    split2 = ensure_split2_hardlink(model_path, ple_path)
    if ple_path and not split2 and not model_path.endswith("-00001-of-00002.gguf"):
        raise RuntimeError(f"llama-bench lacks --ple; pass a -00001-of-00002.gguf split with hardlinked -00002 (ple={ple_path})")
    cmd = [
        os.path.join(BIN_DIR, "llama-bench.exe"),
        "-m", model_path,
        "-ngl", str(ngl),
        "-r", str(reps),
        "-fa", "on",
        "-lzm", "on",
        "-t", "6",
        "-C", "0x555",
        "--prio", "2",
        "--poll", "50",
        "-p", "512",
        "-n", "128",
        "-o", "json",
    ]
    if ncmoe > 0:
        cmd += ["-ncmoe", str(ncmoe)]
    if ple_path:
        cmd += ["-ot", "per_layer_token_embd=CPU"]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=llama_env(), timeout=1200)
    if res.returncode != 0:
        raise RuntimeError(f"llama-bench failed rc={res.returncode}: {res.stderr[-1000:]}")
    return json.loads(res.stdout)


def run_wikitext2_ppl(model_path: str, ngl: int, ncmoe: int, chunks: int, ple_path: str | None) -> dict[str, Any]:
    check_clean_vram()
    cmd = [
        os.path.join(BIN_DIR, "llama-perplexity.exe"),
        "-m", model_path,
        "-f", os.path.join(OLD_DATA_DIR, "wikitext2_raw_test.txt"),
        "-c", "512",
        "-ngl", str(ngl),
        "-fa", "on",
        "-t", "6",
        "-C", "0x555",
        "--prio", "2",
        "--poll", "50",
        "--chunks", str(chunks),
    ] + ple_flags(ple_path)
    if ncmoe > 0:
        cmd += ["-ncmoe", str(ncmoe)]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=llama_env(), timeout=2400)
    out = res.stdout + "\n" + res.stderr
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([\d.]+)\s*\+/-\s*([\d.]+)", out)
    return {
        "ppl": float(m.group(1)) if m else None,
        "ppl_se": float(m.group(2)) if m else None,
        "chunks": chunks,
        "rc": res.returncode,
        "tail": out[-600:],
    }


def start_llama_server(
    model_path: str,
    port: int,
    ctx: int,
    ngl: int,
    ncmoe: int,
    reasoning_effort: str,
    ple_path: str | None,
    log_path: str,
    reasoning_budget: int = 512,
) -> subprocess.Popen:
    check_clean_vram()
    cmd = [
        os.path.join(BIN_DIR, "llama-server.exe"),
        "-m", model_path,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", str(ctx),
        "-ngl", str(ngl),
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-b", "512",
        "-ub", "256",
        "-np", "1",
        "-t", "6",
        "-bs",
        "--poll", "50",
        "--prio", "2",
        "--cache-ram", "0",
        "-ctxcp", "0",
        "--jinja",
    ]
    if reasoning_effort == "off":
        cmd += [
            "--reasoning", "off",
            "--reasoning-budget", "0",
            "--chat-template-kwargs", json.dumps({"enable_thinking": False, "reasoning_effort": "off"}),
        ]
    else:
        if reasoning_budget >= 0:
            cmd += ["--reasoning-budget", str(reasoning_budget)]
        cmd += [
            "--chat-template-kwargs", json.dumps({"enable_thinking": True, "reasoning_effort": reasoning_effort}),
        ]
    cmd += ple_flags(ple_path)
    if ncmoe > 0:
        cmd += ["-ncmoe", str(ncmoe)]

    lf = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=llama_env())
    apply_zen4_process_tuning(proc, is_hybrid_ncmoe=(ncmoe > 0))
    deadline = time.time() + 180.0
    while time.time() < deadline:
        if proc.poll() is not None:
            lf.close()
            tail = open(log_path, encoding="utf-8", errors="replace").read()[-2000:]
            raise RuntimeError(f"llama-server exited early rc={proc.returncode}:\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if r.status == 200 and json.loads(r.read().decode("utf-8")).get("status") == "ok":
                    return proc
        except Exception:
            pass
        time.sleep(1.0)
    proc.terminate()
    raise TimeoutError("Timed out waiting for llama-server /health")


def chat_complete(
    port: int,
    messages: list[dict[str, Any]],
    max_tokens: int,
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 1,
    min_p: float = 0.0,
    presence_penalty: float = 0.0,
    seed: int = 42,
    timeout: float = 180.0,
    tools: list[dict[str, Any]] | None = None,
    suite: str = "Qwen4Eval",
    item_id: str = "",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "presence_penalty": presence_penalty,
        "seed": seed,
        "stream": True,
    }
    if tools:
        payload["tools"] = tools
    return stream_chat_completion(port, payload, timeout=timeout, suite=suite, item_id=item_id, model_hint=_LIVE_HINT)


def exec_with_timeout(code: str, timeout_s: float = 5.0) -> bool:
    try:
        res = subprocess.run(
            [sys.executable, "-"],
            input=code,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            encoding="utf-8",
            errors="replace",
        )
        return res.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    except Exception:
        return False


def eval_humaneval(port: int, limit: int, max_tokens: int, flush_cb=None) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in open(os.path.join(OLD_DATA_DIR, "HumanEval.jsonl"), encoding="utf-8") if ln.strip()]
    if limit > 0:
        rows = rows[:limit]
    items, passed = [], 0
    for idx, row in enumerate(rows):
        pr = f"Complete the following Python function cleanly inside a ```python code block without extra prose.\n\n{row['prompt']}"
        out = chat_complete(port, [{"role": "user", "content": pr}], max_tokens=max_tokens, suite="HumanEval", item_id=f"{idx+1}/{len(rows)} {row['task_id']}")
        txt = out["content"] or out["reasoning"]
        blocks = re.findall(r"```(?:python)?\s*([\s\S]*?)```", txt)
        if blocks:
            code = blocks[-1]
        else:
            code = re.sub(r"^\s*```(?:python)?\s*\n?", "", txt)
            code = re.sub(r"\n?```\s*$", "", code)
        if f"def {row['entry_point']}" not in code:
            full_code = row["prompt"] + "\n" + code + "\n" + row["test"] + f"\ncheck({row['entry_point']})\n"
        else:
            preamble = row["prompt"].split(f"def {row['entry_point']}")[0]
            full_code = preamble + "\n" + code + "\n" + row["test"] + f"\ncheck({row['entry_point']})\n"
        ok = exec_with_timeout(full_code, 5.0)
        if ok:
            passed += 1
        items.append({"task_id": row["task_id"], "ok": ok, "elapsed_s": out["elapsed_s"]})
        log_grade_and_rank("HumanEval", f"{idx+1}/{len(rows)} {row['task_id']}", ok, out["elapsed_s"], out.get("completion_tokens", 0), passed, idx + 1, model_hint=_LIVE_HINT)
        if (idx + 1) % 20 == 0 or idx + 1 == len(rows):
            print(f"  [HumanEval] {idx+1}/{len(rows)}: pass@1={passed/(idx+1)*100:.1f}%", flush=True)
            if flush_cb:
                flush_cb({"n": len(items), "passed": passed, "pass_at_1_pct": round(passed / len(items) * 100.0, 2), "ci95": bootstrap_ci([float(x["ok"]) for x in items]), "items": items})
    emit_ranking_snapshot(f"Leaderboard after HumanEval ({_LIVE_HINT})")
    return {"n": len(items), "passed": passed, "pass_at_1_pct": round(passed / len(items) * 100.0, 2), "ci95": bootstrap_ci([float(x["ok"]) for x in items]), "items": items}


def extract_number(text: str) -> float | None:
    if not text:
        return None
    for pat in (r"####\s*([$€¥]?\s*-?[\d,]+(?:\.\d+)?)", r"\\boxed\{([^{}]+)\}"):
        ms = re.findall(pat, text)
        if ms:
            nums = re.findall(r"-?[\d,]+(?:\.\d+)?", ms[-1])
            if nums:
                try:
                    return float(nums[-1].replace(",", ""))
                except ValueError:
                    pass
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        try:
            return float(nums[-1].replace(",", ""))
        except ValueError:
            pass
    return None


def eval_gsm8k(port: int, limit: int, max_tokens: int, flush_cb=None) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in open(os.path.join(OLD_DATA_DIR, "gsm8k_test.jsonl"), encoding="utf-8") if ln.strip()]
    if limit > 0 and limit < len(rows):
        rng = np.random.default_rng(42)
        idx = sorted(rng.permutation(len(rows))[:limit].tolist())
        rows = [rows[j] for j in idx]
    items, correct = [], 0
    for idx, row in enumerate(rows):
        gold = extract_number(row["answer"])
        pr = f"Solve this math problem step by step and end with '#### <number>'.\n\n{row['question']}"
        out = chat_complete(port, [{"role": "user", "content": pr}], max_tokens=max_tokens, suite="GSM8K", item_id=f"{idx+1}/{len(rows)}")
        pred = extract_number(out["content"] or out["reasoning"])
        ok = pred is not None and gold is not None and abs(pred - gold) < 1e-4
        if ok:
            correct += 1
        items.append({"idx": idx, "ok": ok, "elapsed_s": out["elapsed_s"]})
        log_grade_and_rank("GSM8K", f"{idx+1}/{len(rows)}", ok, out["elapsed_s"], out.get("completion_tokens", 0), correct, idx + 1, model_hint=_LIVE_HINT, note=f"pred={pred} gold={gold}")
        if (idx + 1) % 20 == 0 or idx + 1 == len(rows):
            print(f"  [GSM8K] {idx+1}/{len(rows)}: acc={correct/(idx+1)*100:.1f}%", flush=True)
            if flush_cb:
                flush_cb({"n": len(items), "correct": correct, "acc_pct": round(correct / len(items) * 100.0, 2), "ci95": bootstrap_ci([float(x["ok"]) for x in items]), "items": items})
    emit_ranking_snapshot(f"Leaderboard after GSM8K ({_LIVE_HINT})")
    return {"n": len(items), "correct": correct, "acc_pct": round(correct / len(items) * 100.0, 2), "ci95": bootstrap_ci([float(x["ok"]) for x in items]), "items": items}


def eval_mcq_stratified(port: int, parquet_path: str, group_col: str, per_group: int, max_choices: int, label_prefix: str, max_tokens: int, total_limit: int = 0, flush_cb=None) -> dict[str, Any]:
    rows = pq.read_table(parquet_path).to_pylist()
    if group_col == "__all__":
        selected = rows[:total_limit] if total_limit > 0 else rows
    else:
        by_grp = defaultdict(list)
        for r in rows:
            by_grp[r[group_col]].append(r)
        selected = []
        for g in sorted(by_grp.keys()):
            selected.extend(by_grp[g][:per_group])
        if total_limit > 0:
            selected = selected[:total_limit]

    letters = "ABCDEFGHIJ"[:max_choices]
    items, correct = [], 0
    for idx, r in enumerate(selected):
        q = r["question"]
        if "choices" in r and isinstance(r["choices"], list):
            opts = r["choices"]
            gold_letter = letters[int(r["answer"])]
        elif "options" in r and isinstance(r["options"], list):
            opts = r["options"]
            gold_letter = str(r["answer"]).strip().upper()
        else:
            lbls = r["choices"]["label"]
            txts = r["choices"]["text"]
            opts = txts
            ak = str(r["answerKey"]).strip().upper()
            if ak in lbls:
                gold_letter = letters[lbls.index(ak)]
            else:
                gold_letter = ak
        opt_str = "\n".join(f"{letters[i]}) {opts[i]}" for i in range(len(opts)))
        pr = f"Choose the single best option ({', '.join(letters[:len(opts)])}). End your response with 'Final Answer: <LETTER>'.\n\nQuestion: {q}\n{opt_str}"
        out = chat_complete(port, [{"role": "user", "content": pr}], max_tokens=max_tokens, suite=label_prefix, item_id=f"{idx+1}/{len(selected)}")
        txt = (out["content"] or out["reasoning"]).strip()
        m = re.findall(r"Final Answer:\s*([A-J])\b", txt, re.I)
        if not m:
            m = re.findall(r"\b([A-J])\b", txt[-120:] if txt else "")
        pred = m[-1].upper() if m else ""
        ok = pred == gold_letter
        if ok:
            correct += 1
        items.append({"idx": idx, "group": r.get(group_col, "all"), "ok": ok, "pred": pred, "gold": gold_letter, "elapsed_s": out["elapsed_s"]})
        log_grade_and_rank(label_prefix, f"{idx+1}/{len(selected)}", ok, out["elapsed_s"], out.get("completion_tokens", 0), correct, idx + 1, model_hint=_LIVE_HINT, note=f"pred={pred} gold={gold_letter}")
        if (idx + 1) % 25 == 0 or idx + 1 == len(selected):
            print(f"  [{label_prefix}] {idx+1}/{len(selected)}: acc={correct/(idx+1)*100:.1f}%", flush=True)
            if flush_cb:
                flush_cb({"n": len(items), "correct": correct, "acc_pct": round(correct / len(items) * 100.0, 2), "ci95": bootstrap_ci([float(x["ok"]) for x in items]), "items": items})
    emit_ranking_snapshot(f"Leaderboard after {label_prefix} ({_LIVE_HINT})")
    return {"n": len(items), "correct": correct, "acc_pct": round(correct / len(items) * 100.0, 2), "ci95": bootstrap_ci([float(x["ok"]) for x in items]), "items": items}


def eval_mgsm(port: int, per_lang: int, max_tokens: int, flush_cb=None) -> dict[str, Any]:
    langs = ["de", "es", "fr", "zh", "ja"]
    per_lang_res, items = {}, []
    tot_k = tot_n = 0
    for lg in langs:
        lines = [ln.rstrip("\n").split("\t") for ln in open(os.path.join(OLD_DATA_DIR, f"mgsm_{lg}.tsv"), encoding="utf-8") if "\t" in ln]
        sub = lines[:per_lang]
        k_lg = 0
        for idx, (q, a_str) in enumerate(sub):
            gold = float(a_str.replace(",", "").strip())
            pr = f"Solve this math problem step by step and end with '#### <number>'.\n\n{q}"
            out = chat_complete(port, [{"role": "user", "content": pr}], max_tokens=max_tokens, suite=f"MGSM-{lg}", item_id=f"{idx+1}/{len(sub)}")
            pred = extract_number(out["content"] or out["reasoning"])
            ok = pred is not None and abs(pred - gold) < 1e-4
            if ok:
                k_lg += 1
            items.append({"lang": lg, "idx": idx, "ok": ok})
        tot_k += k_lg
        tot_n += len(sub)
        per_lang_res[lg] = {"n": len(sub), "k": k_lg, "acc_pct": round(k_lg / len(sub) * 100.0, 2)}
        print(f"  [MGSM] {lg}: {k_lg}/{len(sub)} ({k_lg/len(sub)*100:.1f}%)", flush=True)
    res = {"n": tot_n, "correct": tot_k, "acc_pct": round(tot_k / max(tot_n, 1) * 100.0, 2), "per_lang": per_lang_res, "ci95": bootstrap_ci([float(x["ok"]) for x in items]), "items": items}
    if flush_cb:
        flush_cb(res)
    return res


def eval_tool_probe(port: int) -> dict[str, Any]:
    cases = [
        {
            "id": "weather_tool",
            "prompt": "Get the current weather for Berlin in celsius.",
            "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string"}}, "required": ["city"]}}}],
            "expect_fn": "get_weather",
            "expect_arg_substr": "berlin",
        },
        {
            "id": "sql_query_tool",
            "prompt": "Run a read-only SQL query to count active users in the accounts table.",
            "tools": [{"type": "function", "function": {"name": "run_sql", "description": "Run SQL", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}],
            "expect_fn": "run_sql",
            "expect_arg_substr": "accounts",
        },
        {
            "id": "stock_quote_tool",
            "prompt": "Look up the latest stock price for NVDA.",
            "tools": [{"type": "function", "function": {"name": "get_quote", "description": "Fetch stock quote", "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]}}}],
            "expect_fn": "get_quote",
            "expect_arg_substr": "nvda",
        },
        {
            "id": "json_extract",
            "prompt": "Return ONLY valid JSON with keys 'name' (string), 'age' (integer), and 'city' (string) for: Priya is 29 years old and lives in Bengaluru.",
            "tools": None,
            "expect_json": {"name": "Priya", "age": 29, "city": "Bengaluru"},
        },
    ]
    passed = 0
    items = []
    for idx_c, c in enumerate(cases, 1):
        out = chat_complete(port, [{"role": "user", "content": c["prompt"]}], max_tokens=256, tools=c.get("tools"), suite="ToolProbe", item_id=f"{idx_c}/{len(cases)} {c['id']}")
        ok = False
        if c.get("tools"):
            tcs = out.get("tool_calls") or []
            raw = (out["content"] or "") + " " + json.dumps(tcs)
            if tcs:
                fn = (tcs[0].get("function") or {}).get("name", "")
                args_s = json.dumps((tcs[0].get("function") or {}).get("arguments", "")).lower()
                ok = (fn == c["expect_fn"]) and (c["expect_arg_substr"] in args_s)
            elif f"<function={c['expect_fn']}>" in raw and c["expect_arg_substr"] in raw.lower():
                ok = True
        else:
            txt = out["content"].strip()
            m = re.search(r"\{[\s\S]*\}", txt)
            if m:
                try:
                    obj = json.loads(m.group(0))
                    ok = all(obj.get(k) == v for k, v in c["expect_json"].items())
                except Exception:
                    ok = False
        if ok:
            passed += 1
        items.append({"id": c["id"], "ok": ok})
    print(f"  [Tool/JSON Probe] {passed}/{len(cases)} ({passed/len(cases)*100:.1f}%)", flush=True)
    return {"n": len(cases), "passed": passed, "acc_pct": round(passed / len(cases) * 100.0, 2), "items": items}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--ple", default=None)
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--ncmoe", type=int, default=0)
    ap.add_argument("--reasoning-effort", default="off")
    ap.add_argument("--reasoning-budget", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--suites", default="vram,bench,wikitext2_ppl,humaneval,gsm8k,mmlu,arc_c,mmlu_pro,mgsm")
    ap.add_argument("--ppl-chunks", type=int, default=40)
    ap.add_argument("--bench-reps", type=int, default=5)
    ap.add_argument("--limit-he", type=int, default=164)
    ap.add_argument("--limit-gsm", type=int, default=100)
    ap.add_argument("--mmlu-per-subj", type=int, default=4)
    ap.add_argument("--mmlupro-per-cat", type=int, default=8)
    ap.add_argument("--arc-limit", type=int, default=150)
    ap.add_argument("--mgsm-per-lang", type=int, default=20)
    ap.add_argument("--merge-existing", action="store_true")
    args = ap.parse_args()

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    results = {"model": args.model, "size_bytes": os.path.getsize(args.model), "ple": args.ple, "config": vars(args), "metrics": {}}
    if args.merge_existing and os.path.exists(args.out_json):
        try:
            old = json.load(open(args.out_json, encoding="utf-8"))
            results["metrics"] = dict(old.get("metrics", {}))
        except Exception:
            pass

    def _flush():
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    with gpu_lock():
        if "vram" in suites:
            results["metrics"]["vram_probe"] = probe_vram_and_ncmoe(args.model, args.ctx, args.ncmoe, args.ple, args.out_json + ".vram.log")
            print("[VRAM]", results["metrics"]["vram_probe"], flush=True)
            _flush()
        if "bench" in suites:
            results["metrics"]["llama_bench"] = run_llama_bench(args.model, args.ngl, args.ncmoe, args.bench_reps, args.ple)
            _flush()
        if "wikitext2_ppl" in suites:
            results["metrics"]["wikitext2_ppl"] = run_wikitext2_ppl(args.model, args.ngl, args.ncmoe, args.ppl_chunks, args.ple)
            print("[WikiText-2]", results["metrics"]["wikitext2_ppl"]["ppl"], "+/-", results["metrics"]["wikitext2_ppl"]["ppl_se"], flush=True)
            _flush()

        server_suites = [s for s in suites if s not in ("vram", "bench", "wikitext2_ppl")]
        if server_suites:
            proc = start_llama_server(args.model, args.port, args.ctx, args.ngl, args.ncmoe, args.reasoning_effort, args.ple, args.out_json + ".server.log", args.reasoning_budget)
            try:
                for s in server_suites:
                    emit_banner(f"QWEN4 SUITE {s.upper()} | {_LIVE_HINT}")
                    print(f"[*] Running suite: {s}", flush=True)
                    if s == "humaneval":
                        results["metrics"]["humaneval"] = eval_humaneval(args.port, args.limit_he, args.max_tokens, lambda d: (results["metrics"].__setitem__("humaneval", d), _flush()))
                    elif s == "gsm8k":
                        results["metrics"]["gsm8k"] = eval_gsm8k(args.port, args.limit_gsm, args.max_tokens, lambda d: (results["metrics"].__setitem__("gsm8k", d), _flush()))
                    elif s == "mmlu":
                        results["metrics"]["mmlu"] = eval_mcq_stratified(args.port, os.path.join(NEW_DATA_DIR, "mmlu_test.parquet"), "subject", args.mmlu_per_subj, 4, "MMLU", min(args.max_tokens, 512), flush_cb=lambda d: (results["metrics"].__setitem__("mmlu", d), _flush()))
                    elif s == "mmlu_pro":
                        results["metrics"]["mmlu_pro"] = eval_mcq_stratified(args.port, os.path.join(NEW_DATA_DIR, "mmlu_pro_test.parquet"), "category", args.mmlupro_per_cat, 10, "MMLU-Pro", args.max_tokens, flush_cb=lambda d: (results["metrics"].__setitem__("mmlu_pro", d), _flush()))
                    elif s == "arc_c":
                        results["metrics"]["arc_c"] = eval_mcq_stratified(args.port, os.path.join(NEW_DATA_DIR, "arc_c_test.parquet"), "__all__", 1, 5, "ARC-C", min(args.max_tokens, 512), total_limit=args.arc_limit, flush_cb=lambda d: (results["metrics"].__setitem__("arc_c", d), _flush()))
                    elif s == "mgsm":
                        results["metrics"]["mgsm"] = eval_mgsm(args.port, args.mgsm_per_lang, args.max_tokens, lambda d: (results["metrics"].__setitem__("mgsm", d), _flush()))
                    elif s == "tool_probe":
                        results["metrics"]["tool_probe"] = eval_tool_probe(args.port)
                    _flush()
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
    _flush()
    print(f"[+] Eval finished -> {args.out_json}")


if __name__ == "__main__":
    main()
