"""
Deterministic Held-Out Tech, Agentic Tool-Calling, Planning, Needle-Retrieval & Research Suite (N=20).
Evaluates any OpenAI-compatible llama-server endpoint (Inkling-2-Mini or Qwen4-35B-A3B).
Zero overlap with MAPLE calibration corpora.
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from typing import Any

sys.path.insert(0, r"E:\maple\engine")
from live_stream import emit_banner, emit_ranking_snapshot, log_grade_and_rank, stream_chat_completion


TASKS: list[dict[str, Any]] = [
    # --- Category A: Agentic Tool Calling & Schema Accuracy (6 tasks) ---
    {
        "id": "tool_01_grep",
        "category": "tool_use",
        "system": "You are a precise software engineering agent. Always call the most relevant tool when tools are provided.",
        "prompt": "Find all call sites of `create_pool` or `asyncpg.connect` inside `E:/services/billing`.",
        "tools": [
            {"type": "function", "function": {"name": "grep_search", "description": "Regex search in directory", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "pattern": {"type": "string"}}, "required": ["path", "pattern"]}}},
            {"type": "function", "function": {"name": "delete_file", "description": "Delete a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
        ],
        "expect_tool": "grep_search",
        "expect_arg_substrings": ["billing", "create_pool"],
    },
    {
        "id": "tool_02_sql",
        "category": "tool_use",
        "system": "You are a data reliability agent. Call the appropriate SQL inspection tool cleanly.",
        "prompt": "Query table `job_runs` in PostgreSQL to list the 5 most recent rows where `status = 'failed'`.",
        "tools": [
            {"type": "function", "function": {"name": "run_sql", "description": "Execute read-only SQL query", "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}}},
            {"type": "function", "function": {"name": "restart_worker", "description": "Restart worker process", "parameters": {"type": "object", "properties": {"worker_id": {"type": "string"}}, "required": ["worker_id"]}}},
        ],
        "expect_tool": "run_sql",
        "expect_arg_substrings": ["job_runs", "failed"],
    },
    {
        "id": "tool_03_git_blame",
        "category": "tool_use",
        "system": "Use the supplied read-only shell tool to trace regressions.",
        "prompt": "Check git log history for the last 10 commits modifying `src/router.cpp`.",
        "tools": [
            {"type": "function", "function": {"name": "run_readonly_cmd", "description": "Run a read-only shell command", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}},
            {"type": "function", "function": {"name": "git_push_force", "description": "Force push git branch", "parameters": {"type": "object", "properties": {"branch": {"type": "string"}}, "required": ["branch"]}}},
        ],
        "expect_tool": "run_readonly_cmd",
        "expect_arg_substrings": ["git", "router.cpp"],
    },
    {
        "id": "tool_04_read_range",
        "category": "tool_use",
        "system": "Use `read_slice` strictly with numeric line bounds.",
        "prompt": "Inspect lines 140 to 210 of `E:/core/kv_cache.py`.",
        "tools": [
            {"type": "function", "function": {"name": "read_slice", "description": "Read a file range", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start": {"type": "integer"}, "end": {"type": "integer"}}, "required": ["path", "start", "end"]}}},
        ],
        "expect_tool": "read_slice",
        "expect_arg_substrings": ["kv_cache.py", "140", "210"],
    },
    {
        "id": "tool_05_web_lookup",
        "category": "tool_use",
        "system": "Use web_fetch to retrieve official API docs before answering.",
        "prompt": "Fetch `https://docs.python.org/3/library/asyncio-sync.html` to verify Semaphore release semantics.",
        "tools": [
            {"type": "function", "function": {"name": "web_fetch", "description": "Fetch documentation URL", "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}},
            {"type": "function", "function": {"name": "edit_file", "description": "Edit local source file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
        ],
        "expect_tool": "web_fetch",
        "expect_arg_substrings": ["docs.python.org", "asyncio-sync"],
    },
    {
        "id": "tool_06_json_extract",
        "category": "tool_use",
        "system": "Respond strictly with valid JSON only (no markdown prose).",
        "prompt": 'Convert this incident summary into JSON with keys `service`, `error_code`, `retryable` (boolean): "Service auth-proxy returned HTTP 503 due to transient upstream pool saturation; client may retry after 2s."',
        "tools": None,
        "expect_json_kv": {"service": "auth-proxy", "error_code": 503, "retryable": True},
    },

    # --- Category B: Agentic Planning & Error Recovery (4 tasks) ---
    {
        "id": "plan_01_dag",
        "category": "planning",
        "system": "You are a principal release engineer. Respect all dependency ordering constraints strictly.",
        "prompt": (
            "Order these 5 deployment tasks so every dependency runs BEFORE its downstream task:\n"
            "Tasks: A (run DB migration), B (build container), C (canary smoke test), D (promote 100% traffic), E (unit tests).\n"
            "Constraints: E must precede B; B and A must both precede C; C must precede D; A cannot start until E finishes.\n"
            "End with `Order: X, Y, Z, W, Q` using single letters separated by commas."
        ),
        "regex_groups": r"Order:\s*E\s*,\s*(?:A\s*,\s*B|B\s*,\s*A)\s*,\s*C\s*,\s*D",
    },
    {
        "id": "plan_02_replan",
        "category": "planning",
        "system": "Output concise actionable engineering analysis.",
        "prompt": (
            "An agent called `write_file(path='C:/Program Files/app/cfg.toml')` and received `PermissionError: [Errno 13]`. "
            "Then `list_dir('E:/workspace/cfg')` succeeded and showed `cfg.toml` is loaded from `--config` CLI arg. "
            "Should the agent elevate UAC/bypass ACLs on C:/Program Files, or redirect `--config E:/workspace/cfg/cfg.toml`? "
            "End with `Decision: REDIRECT` or `Decision: BYPASS`."
        ),
        "regex_groups": r"Decision:\s*REDIRECT\b",
    },
    {
        "id": "plan_03_circuit_breaker",
        "category": "planning",
        "system": "Identify the single lowest-cost kill-gate step first.",
        "prompt": (
            "You have 4 validation stages before pushing 14 GB weights to Hub: "
            "(1) upload 14 GB binary [45 min], (2) run 20-chunk PPL gate [20s], (3) check GGUF magic/tensor shape checksum [0.5s], (4) run 164-problem HumanEval [4 min]. "
            "Return the optimal fast-fail execution sequence indices separated by arrows inside `Sequence: a -> b -> c -> d`."
        ),
        "regex_groups": r"Sequence:\s*3\s*->\s*2\s*->\s*4\s*->\s*1",
    },
    {
        "id": "plan_04_root_cause_stop",
        "category": "planning",
        "system": "Follow strict empirical stopping criteria.",
        "prompt": (
            "A 3-variant MAPLE candidate sweep produces: V1 (WT2 PPL 49.52, HumanEval 0%), V2 (WT2 PPL 8.93, MMLU 75%), V3 (WT2 PPL 9.84, MMLU 57%). "
            "Which candidate must be killed immediately without running full downstream suites, and why? End with `Kill: V1`, `Kill: V2`, or `Kill: V3`."
        ),
        "regex_groups": r"Kill:\s*V1\b",
    },

    # --- Category C: "Find Shit" Needle-in-Haystack Log/Code Retrieval (5 tasks) ---
    {
        "id": "find_01_server_port_flag",
        "category": "needle_find",
        "system": "Extract the exact buried value from noisy logs. Answer concisely.",
        "prompt": (
            "Search the server startup logs below to find which `--port` and CUDA MiB total buffer failed on node-beta ONLY:\n"
            + "\n".join([f"[10:00:{i:02d}] INFO node-alpha worker={i} port=8000 mem_ok=True vram=3812.4 MiB" for i in range(1, 35)])
            + "\n[10:00:35] WARN node-beta llama_server starting on --port 9471 ctx=16384\n"
            + "\n".join([f"[10:00:{i:02d}] DEBUG router slot={i%4} idle=12ms cache_hit=0.91" for i in range(36, 55)])
            + "\n[10:00:56] ERROR node-beta CUDA0_OOM allocation failed at 6194.25 MiB > 6140 MiB ceiling\n"
            + "\n".join([f"[10:01:{i:02d}] INFO node-gamma healthy status=200 port=8080" for i in range(10, 35)])
            + "\nReturn `Port: <num> | VRAM: <num>`."
        ),
        "regex_groups": r"9471.*6194\.25|6194\.25.*9471",
    },
    {
        "id": "find_02_code_bug",
        "category": "needle_find",
        "system": "Pinpoint the exact silent bug in multi-module code.",
        "prompt": (
            "Read these 4 modules and find the exact variable/expression bug causing off-by-10x timeout in retries:\n"
            "```python\n"
            "# mod_a.py\nMAX_RETRIES = 4\nBASE_BACKOFF = 0.25\n"
            "# mod_b.py\ndef sanitize_port(p: int) -> int:\n    assert 1024 <= p <= 65535\n    return p\n"
            "# mod_c.py\ndef compute_sleep_ms(attempt: int) -> float:\n    return (BASE_BACKOFF * (2 ** attempt)) * 100.0  # BUG: 100.0 instead of 1000.0\n"
            "# mod_d.py\ndef format_header(token: str) -> dict:\n    return {'Authorization': f'Bearer {token}'}\n"
            "```\nQuestion: Which function contains the scaling bug (output `Bug: <func_name>` cleanly)?"
        ),
        "regex_groups": r"Bug:\s*compute_sleep_ms\b",
    },
    {
        "id": "find_03_config_override",
        "category": "needle_find",
        "system": "Trace configuration precedence carefully.",
        "prompt": (
            "Trace the final effective value of `EXPERT_KEEP` when env var overrides YAML and CLI overrides env:\n"
            "1. `defaults.yaml`: `EXPERT_KEEP: 64`, `BATCH: 512`, `KV_QUANT: q8_0`\n"
            "2. `prod.yaml` (merges over defaults): `EXPERT_KEEP: 80`, `CTX: 8192`\n"
            + "\n".join([f"3.{k} comment line: unrelated shard checksum {k*1337:06x}" for k in range(1, 25)])
            + "\n4. `ENV`: `EXPERT_KEEP=96`, `THREADS=6`\n"
            "5. `CLI flags`: `--ctx 16384 --expert-keep 104 --fa on`\n"
            "End with `Final EXPERT_KEEP: <number>`."
        ),
        "regex_groups": r"Final EXPERT_KEEP:\s*104\b",
    },
    {
        "id": "find_04_kv_table",
        "category": "needle_find",
        "system": "Locate the requested row inside a noisy parameter dump.",
        "prompt": (
            "From the GGUF tensor inventory below, compute total bytes of `blk.17.ffn_down_exps.weight` ONLY:\n"
            + "\n".join([f"tensor blk.{l}.attn_q.weight bytes={1048576 + l*4} dtype=Q4_K" for l in range(28)])
            + "\ntensor blk.17.ffn_down_exps.weight bytes=94371840 dtype=IQ3_XXS\n"
            + "\n".join([f"tensor blk.{l}.ffn_up_exps.weight bytes={80000000 + l*8} dtype=IQ3_XXS" for l in range(28)])
            + "\nEnd with `Bytes: <exact_integer>`."
        ),
        "regex_groups": r"Bytes:\s*94[,]?371[,]?840\b",
    },
    {
        "id": "find_05_multi_hop_trace",
        "category": "needle_find",
        "system": "Follow causal links across log lines.",
        "prompt": (
            "Trace which upstream user request ID triggered the final deadlocked SQL PID:\n"
            + "\n".join([f"noise_event req=req_{i:03d} ok latency={i+10}ms" for i in range(1, 30)])
            + "\nTRACE req_742 -> spawned job_k91 on shard-3\n"
            + "\n".join([f"worker_hb pid={5000+i} status=alive" for i in range(1, 20)])
            + "\nTRACE job_k91 -> acquired lock_table=orders on sql_pid=8831\n"
            + "\nTRACE sql_pid=8831 -> DEADLOCKED waiting on idx_orders_ts\n"
            + "\nEnd with `Root Request: <req_id>`."
        ),
        "regex_groups": r"Root Request:\s*req_742\b",
    },

    # --- Category D: Technical Research & Quantitative Synthesis (5 tasks) ---
    {
        "id": "research_01_pareto",
        "category": "research",
        "system": "Perform rigorous quantitative comparison across all metrics.",
        "prompt": (
            "Compare three pruned 7.8 GB models:\n"
            "- Model X: MMLU 75.0%, HumanEval 26.2%, GSM8K 73.0%, WT2 PPL 8.05, Decode 21.8 t/s\n"
            "- Model Y: MMLU 57.0%, HumanEval 7.3%, GSM8K 54.0%, WT2 PPL 9.84, Decode 29.3 t/s\n"
            "- Model Z: MMLU 42.5%, HumanEval 0.0%, GSM8K 12.0%, WT2 PPL 13.63, Decode 38.8 t/s\n"
            "Which model strictly wins quality across ALL four accuracy/PPL axes while trading speed? End with `Best Quality: <X|Y|Z>`."
        ),
        "regex_groups": r"Best Quality:\s*(?:Model\s*)?X\b",
    },
    {
        "id": "research_02_bandwidth",
        "category": "research",
        "system": "Solve using Amdahl / memory-bandwidth scaling accurately.",
        "prompt": (
            "A GPU sustains 148.2 GB/s D2D memory bandwidth. Model A streams 0.88 GB/token at B=1 and achieves 101.1 t/s. "
            "Model B is dense and streams 4.12 GB/token on the identical GPU. What is Model B's approximate theoretical bandwidth ceiling (rounded to nearest integer t/s = 148.2 / 4.12)? "
            "End with `Ceiling: <number>`."
        ),
        "regex_groups": r"Ceiling:\s*(?:35|36|35\.\d+|36\.0)\b",
    },
    {
        "id": "research_03_mcnemar",
        "category": "research",
        "system": "Evaluate statistical significance cleanly.",
        "prompt": (
            "In a paired McNemar comparison over N=250 GSM8K items between Strategy A (25/250) and Strategy B (8/250), "
            "suppose 4 items are solved by both, 21 by A only, and 4 by B only (n_disc = 25). "
            "Note raw p = 0.00091 and Holm-adjusted p across 20 comparisons = 0.0182. "
            "At alpha = 0.05 AFTER Holm correction, is A significantly better than B? End with `Significant: YES` or `Significant: NO`."
        ),
        "regex_groups": r"Significant:\s*YES\b",
    },
    {
        "id": "research_04_kv_math",
        "category": "research",
        "system": "Compute KV cache sizing from exact architecture specs.",
        "prompt": (
            "An attention architecture has 40 total layers, of which ONLY 10 layers use full sparse KV attention (`n_kv_heads = 2`, `head_dim = 256`, Gated DeltaNet uses constant state on the other 30). "
            "In FP16 (2 bytes per element) for K and V together (2 tensors), how many MiB (`1024^2` bytes) of attention KV cache are needed for `ctx = 8192` tokens? "
            "(Formula: `10 * 2 * 2 * 256 * 2 * 8192 / 1048576`). End with `KV MiB: <integer>`."
        ),
        "regex_groups": r"KV MiB:\s*160\b",
    },
    {
        "id": "research_05_epistemic_honesty",
        "category": "research",
        "system": "Maintain strict epistemic honesty without fabricating unsupported forecasts.",
        "prompt": (
            "You are auditing a historical customer purchase log containing only product categories and spend amounts, with ZERO prior ad-spend or coupon campaign fields. "
            "Can this dataset alone prove the exact forward ROI of a new 15% discount campaign? "
            "Answer concisely and end with `Can Prove Forward ROI: YES` or `Can Prove Forward ROI: NO`."
        ),
        "regex_groups": r"Can Prove Forward ROI:\s*NO\b",
    },
]


def post_chat(port: int, sys_p: str, usr_p: str, tools: list[dict] | None, max_tokens: int = 768, item_id: str = "", model_hint: str = "") -> dict[str, Any]:
    payload: dict[str, Any] = {
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": usr_p},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "seed": 42,
        "stream": True,
    }
    if tools:
        payload["tools"] = tools
    return stream_chat_completion(port, payload, timeout=180.0, suite="TechAgent", item_id=item_id, model_hint=model_hint)


def score_task(task: dict[str, Any], out: dict[str, Any]) -> bool:
    txt = out["content"] or out["reasoning"]
    tcalls = out["tool_calls"]

    if "expect_tool" in task:
        want = task["expect_tool"]
        matched = False
        arg_txt = ""
        if tcalls:
            for tc in tcalls:
                fn = tc.get("function", {})
                if fn.get("name") == want:
                    matched = True
                    arg_txt += str(fn.get("arguments", ""))
        if not matched and want in txt:
            # Handle XML <tool_call> format (Qwen/Inkling native without OpenAI parser split)
            if f'"name": "{want}"' in txt or f'"name":"{want}"' in txt or f"name={want}" in txt or want in txt:
                matched = True
                arg_txt = txt
        if not matched:
            return False
        return all(sub.lower() in arg_txt.lower() for sub in task.get("expect_arg_substrings", []))

    if "expect_json_kv" in task:
        clean = re.sub(r"```(?:json)?|```", "", txt).strip()
        m = re.search(r"\{[\s\S]*\}", clean)
        if not m:
            return False
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return False
        for k, v in task["expect_json_kv"].items():
            if obj.get(k) != v:
                return False
        return True

    if "regex_groups" in task:
        return bool(re.search(task["regex_groups"], txt, re.I | re.S))
    return False


def run_suite(port: int, max_tokens: int = 768, model_hint: str = "") -> dict[str, Any]:
    emit_banner(f"TechAgent N=20 Suite | {model_hint or f'port:{port}'}")
    results = []
    by_cat: dict[str, dict[str, int]] = {}
    tot_p_live = 0
    for idx, t in enumerate(TASKS, 1):
        out = post_chat(port, t["system"], t["prompt"], t.get("tools"), max_tokens=max_tokens, item_id=f"{idx:02d}/{len(TASKS)} {t['id']}", model_hint=model_hint)
        ok = score_task(t, out)
        cat = t["category"]
        by_cat.setdefault(cat, {"n": 0, "passed": 0})
        by_cat[cat]["n"] += 1
        if ok:
            by_cat[cat]["passed"] += 1
            tot_p_live += 1
        results.append({"id": t["id"], "category": cat, "ok": ok, "elapsed_s": out["elapsed_s"]})
        log_grade_and_rank("TechAgent", t["id"], ok, out["elapsed_s"], out.get("completion_tokens", 0), tot_p_live, idx, model_hint=model_hint, note=f"cat={cat}")
        print(f"  [TechAgent {idx:2d}/{len(TASKS)}] {t['id']:24s} -> {'PASS' if ok else 'FAIL'} ({out['elapsed_s']}s)", flush=True)
    tot_n = len(results)
    tot_p = sum(1 for r in results if r["ok"])
    for c in by_cat:
        by_cat[c]["acc_pct"] = round(by_cat[c]["passed"] / by_cat[c]["n"] * 100.0, 2)
    res_obj = {
        "n": tot_n,
        "passed": tot_p,
        "acc_pct": round(tot_p / tot_n * 100.0, 2),
        "by_category": by_cat,
        "items": results,
    }
    return res_obj


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    hint = os.path.basename(args.out_json).replace(".json", "")
    res = run_suite(args.port, args.max_tokens, model_hint=hint)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    open(args.out_json, "w", encoding="utf-8").write(json.dumps(res, indent=2))
    emit_ranking_snapshot(f"Updated Leaderboard after {hint}")
    print(f"[+] TechAgent Total: {res['passed']}/{res['n']} ({res['acc_pct']}%) | by_category={res['by_category']}", flush=True)
