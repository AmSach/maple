"""
Realtime SSE token-by-token live streamer and grader/ranker log publisher for MAPLE evaluations.
Independently colorizes every input, reasoning trace, final output, tool call, grade badge,
ranking tier, and pipeline event, writing to:
  E:\\maple\\logs\\live_eval_stream.log
"""

from __future__ import annotations

import glob
import json
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Any

LIVE_LOG_PATH = r"E:\maple\logs\live_eval_stream.log"
_LOCK = threading.Lock()
_CONSEC_CONN_ERRS: dict[int, int] = {}

# Independent ANSI 256-color palette per stream event category
C_RESET = "\x1b[0m"
C_BOLD = "\x1b[1m"
C_BANNER = "\x1b[1;38;5;213m"       # Neon pink header banners
C_HDR = "\x1b[1;38;5;51m"           # Electric cyan prompt headers
C_SYS_TAG = "\x1b[1;38;5;75m"       # Steel blue [SYSTEM] tag
C_SYS_TXT = "\x1b[38;5;111m"        # Soft periwinkle system instructions
C_USR_TAG = "\x1b[1;38;5;220m"      # Bright gold [USER] tag
C_USR_TXT = "\x1b[38;5;222m"        # Warm amber prompt input
C_TOOLS_TAG = "\x1b[1;38;5;178m"    # Ochre [TOOLS] tag
C_TOOLS_TXT = "\x1b[38;5;180m"      # Pale sand tool declaration list
C_THINK_TAG = "\x1b[1;38;5;141m"    # Orchid [THINK] tag
C_THINK_TXT = "\x1b[38;5;183m"      # Muted lavender chain-of-thought tokens
C_OUT_TAG = "\x1b[1;38;5;82m"       # Vivid lime [OUTPUT] tag
C_OUT_TXT = "\x1b[38;5;156m"        # Crisp mint answer/code tokens
C_TC_TAG = "\x1b[1;38;5;207m"       # Hot pink [TOOL_CALL] tag
C_TC_FN = "\x1b[1;38;5;201m"        # Magenta function name
C_TC_ARGS = "\x1b[38;5;45m"         # Aqua live JSON arguments
C_PASS_BG = "\x1b[1;97;42m"         # Emerald PASS pill
C_FAIL_BG = "\x1b[1;97;41m"         # Crimson FAIL pill
C_SCORE = "\x1b[1;38;5;51m"         # Cyan running score
C_SPEED = "\x1b[38;5;44m"           # Teal timing/throughput
C_NOTE = "\x1b[38;5;249m"           # Neutral gray metadata note
C_ERR = "\x1b[1;38;5;196m"          # Bright red errors

# Legacy exported constants for callers importing C_CYAN/C_GREEN/C_YELLOW
C_DIM = "\x1b[38;5;242m"
C_CYAN = "\x1b[38;5;51m"
C_YELLOW = "\x1b[38;5;220m"
C_GREEN = "\x1b[38;5;82m"
C_RED = "\x1b[38;5;196m"
C_MAGENTA = "\x1b[38;5;213m"


def _emit(text: str) -> None:
    os.makedirs(os.path.dirname(LIVE_LOG_PATH), exist_ok=True)
    with _LOCK:
        if os.path.exists(LIVE_LOG_PATH) and os.path.getsize(LIVE_LOG_PATH) > 100_000_000:
            bak = LIVE_LOG_PATH + ".prev"
            if os.path.exists(bak):
                os.remove(bak)
            os.replace(LIVE_LOG_PATH, bak)
        with open(LIVE_LOG_PATH, "a", encoding="utf-8", errors="replace") as f:
            f.write(text)
            f.flush()


def emit_banner(title: str) -> None:
    ts = time.strftime("%H:%M:%S")
    _emit(f"\n{C_BANNER}========================================================================\n[{ts}] {title}\n========================================================================{C_RESET}\n")


def emit_info(tag: str, message: str, color: str = C_CYAN) -> None:
    ts = time.strftime("%H:%M:%S")
    _emit(f"{C_DIM}[{ts}]{C_RESET} {color}{C_BOLD}[{tag}]{C_RESET} {color}{message}{C_RESET}\n")


def stream_chat_completion(
    port: int,
    payload: dict[str, Any],
    timeout: float = 180.0,
    suite: str = "",
    item_id: str = "",
    model_hint: str = "",
) -> dict[str, Any]:
    req_payload = dict(payload)
    req_payload["stream"] = True
    req_payload["stream_options"] = {"include_usage": True}

    ts = time.strftime("%H:%M:%S")
    header = f"\n{C_HDR}--- [{ts}] {model_hint or 'model'} | {suite or 'eval'} | {item_id or 'item'} ---{C_RESET}\n"
    prompt_lines = []
    for m in req_payload.get("messages", []):
        role = m.get("role", "user").lower()
        c = (m.get("content") or "").strip()
        if role == "system":
            prompt_lines.append(f"{C_SYS_TAG}[SYSTEM]{C_RESET} {C_SYS_TXT}{c}{C_RESET}")
        elif role == "assistant":
            prompt_lines.append(f"{C_OUT_TAG}[ASSISTANT]{C_RESET} {C_OUT_TXT}{c}{C_RESET}")
        else:
            prompt_lines.append(f"{C_USR_TAG}[USER]{C_RESET} {C_USR_TXT}{c}{C_RESET}")
    if req_payload.get("tools"):
        tnames = [t.get("function", {}).get("name", "?") for t in req_payload["tools"]]
        prompt_lines.append(f"{C_TOOLS_TAG}[TOOLS]{C_RESET} {C_TOOLS_TXT}{', '.join(tnames)}{C_RESET}")
    _emit(header + "\n".join(prompt_lines) + "\n")

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(req_payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.time()
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tc_map: dict[int, dict[str, Any]] = {}
    prompt_tokens = 0
    completion_tokens = 0
    phase = None  # "think" | "ans" | "tool"
    in_inline_think = False

    def _switch_phase(target: str) -> None:
        nonlocal phase
        if phase == target:
            return
        if phase is not None:
            if phase == "tool":
                _emit(f"{C_RESET})\n")
            else:
                _emit(f"{C_RESET}\n")
        if target == "think":
            _emit(f"{C_THINK_TAG}[THINK]{C_RESET} {C_THINK_TXT}")
        elif target == "ans":
            _emit(f"{C_OUT_TAG}[OUTPUT]{C_RESET}\n{C_OUT_TXT}")
        elif target == "tool":
            _emit(f"{C_TC_TAG}[TOOL_CALL]{C_RESET} ")
        phase = target

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    ev = json.loads(data_str)
                except Exception:
                    continue
                usage = ev.get("usage")
                if isinstance(usage, dict):
                    completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                    prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                choices = ev.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}

                r_tok = delta.get("reasoning_content")
                if r_tok is None:
                    r_tok = delta.get("reasoning")
                if r_tok:
                    _switch_phase("think")
                    reasoning_parts.append(r_tok)
                    _emit(r_tok)

                c_tok = delta.get("content")
                if c_tok:
                    if "<think>" in c_tok:
                        in_inline_think = True
                        c_tok = c_tok.replace("<think>", "")
                    if "</think>" in c_tok:
                        pre, post = c_tok.split("</think>", 1)
                        if pre:
                            _switch_phase("think")
                            reasoning_parts.append(pre)
                            _emit(pre)
                        in_inline_think = False
                        c_tok = post
                    if c_tok:
                        if in_inline_think:
                            _switch_phase("think")
                            reasoning_parts.append(c_tok)
                            _emit(c_tok)
                        else:
                            _switch_phase("ans")
                            content_parts.append(c_tok)
                            _emit(c_tok)

                tcs = delta.get("tool_calls") or []
                for tc in tcs:
                    idx = int(tc.get("index", 0))
                    entry = tc_map.setdefault(idx, {"id": tc.get("id") or f"call_{idx}", "type": "function", "function": {"name": "", "arguments": ""}})
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] += fn["name"]
                        _switch_phase("tool")
                        _emit(f"{C_TC_FN}{fn['name']}{C_RESET}{C_TC_ARGS}(")
                    if fn.get("arguments"):
                        if phase != "tool":
                            _switch_phase("tool")
                            _emit(C_TC_ARGS)
                        entry["function"]["arguments"] += fn["arguments"]
                        _emit(fn["arguments"])

        if phase == "tool":
            _emit(f"{C_RESET})\n")
        elif phase is not None:
            _emit(f"{C_RESET}\n")

    except urllib.error.HTTPError as e:
        with _LOCK:
            _CONSEC_CONN_ERRS[port] = 0
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        _emit(f"\n{C_ERR}[HTTP ERROR {e.code}]{C_RESET} {err_body[:200]}\n")
        return {
            "content": "".join(content_parts),
            "reasoning": "".join(reasoning_parts),
            "tool_calls": [tc_map[k] for k in sorted(tc_map)],
            "elapsed_s": round(time.time() - t0, 3),
            "completion_tokens": completion_tokens,
            "prompt_tokens": prompt_tokens,
            "error": f"HTTP {e.code}: {err_body[:200]}",
        }
    except Exception as e:
        err_str = str(e)
        err_lower = err_str.lower()
        is_conn_dead = any(
            token in err_lower
            for token in (
                "10061",
                "10054",
                "connection refused",
                "connection reset",
                "remotedisconnected",
                "actively refused",
            )
        )
        with _LOCK:
            if is_conn_dead:
                _CONSEC_CONN_ERRS[port] = _CONSEC_CONN_ERRS.get(port, 0) + 1
                conn_err_count = _CONSEC_CONN_ERRS[port]
            else:
                _CONSEC_CONN_ERRS[port] = 0
                conn_err_count = 0
        _emit(f"\n{C_ERR}[STREAM ERROR]{C_RESET} {e}\n")
        if is_conn_dead and conn_err_count >= 2 and os.environ.get("MAPLE_ABORT_ON_SERVER_DEATH", "1") == "1":
            _emit(
                f"{C_ERR}[FATAL]{C_RESET} llama-server on port {port} appears dead "
                f"({conn_err_count} consecutive connection failures): {e}\n"
            )
            raise RuntimeError(
                f"llama-server on port {port} died ({conn_err_count} consecutive connection errors): {e}"
            ) from e
        return {
            "content": "".join(content_parts),
            "reasoning": "".join(reasoning_parts),
            "tool_calls": [tc_map[k] for k in sorted(tc_map)],
            "elapsed_s": round(time.time() - t0, 3),
            "completion_tokens": completion_tokens,
            "prompt_tokens": prompt_tokens,
            "error": f"Request error: {e}",
        }

    with _LOCK:
        _CONSEC_CONN_ERRS[port] = 0
    dt = time.time() - t0
    if completion_tokens == 0:
        completion_tokens = max(1, (len("".join(reasoning_parts)) + len("".join(content_parts))) // 4)
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": [tc_map[k] for k in sorted(tc_map)],
        "elapsed_s": round(dt, 3),
        "completion_tokens": completion_tokens,
        "prompt_tokens": prompt_tokens,
    }


def log_grade_and_rank(
    suite: str,
    item_id: str,
    ok: bool,
    elapsed_s: float,
    comp_toks: int,
    passed_so_far: int,
    total_so_far: int,
    model_hint: str = "",
    note: str = "",
) -> None:
    pct = (passed_so_far / total_so_far * 100.0) if total_so_far else 0.0
    tps = (comp_toks / elapsed_s) if elapsed_s > 0.05 and comp_toks > 0 else 0.0
    badge = f"{C_PASS_BG} PASS {C_RESET}" if ok else f"{C_FAIL_BG} FAIL {C_RESET}"
    extra = f" | {C_NOTE}{note}{C_RESET}" if note else ""
    line = (
        f"{C_BOLD}[GRADE]{C_RESET} {C_HDR}{model_hint}{C_RESET} | {C_USR_TXT}{suite}{C_RESET} | {item_id} => {badge} "
        f"| {C_SPEED}{elapsed_s:.2f}s ({tps:.1f} tok/s, {comp_toks} tok){C_RESET} "
        f"| Score: {C_SCORE}{passed_so_far}/{total_so_far} ({pct:.1f}%){C_RESET}{extra}\n"
    )
    _emit(line)


def emit_ranking_snapshot(title: str = "LIVE CROSS-MODEL RANKING") -> None:
    rows = []
    for p in sorted(glob.glob(r"E:\maple\logs\*.json")):
        try:
            j = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        bn = os.path.basename(p)
        if "agent20" in bn or "tech_agent_baseline" in bn or bn.endswith("_N20.json"):
            if "acc_pct" in j:
                cats = j.get("by_category") or {}
                rows.append((
                    j["acc_pct"],
                    bn.replace(".json", ""),
                    f"TechAgent={j['passed']}/{j['n']} ({j['acc_pct']}%)",
                    f"tool={cats.get('tool_use',{}).get('acc_pct','-')}% plan={cats.get('planning',{}).get('acc_pct','-')}% find={cats.get('needle_find',{}).get('acc_pct','-')}% res={cats.get('research',{}).get('acc_pct','-')}%",
                ))
        elif "metrics" in j and ("bakeoff" in bn or "full" in bn or "he50" in bn):
            m = j["metrics"]
            he = (m.get("humaneval") or {}).get("pass_at_1_pct")
            gsm = (m.get("gsm8k") or {}).get("acc_pct")
            ppl = (m.get("wikitext2_ppl") or {}).get("ppl")
            if he is not None or gsm is not None:
                rows.append((
                    (he or 0.0) * 0.5 + (gsm or 0.0) * 0.5,
                    bn.replace(".json", ""),
                    f"HE={he}% GSM={gsm}%",
                    f"WT2_PPL={ppl if ppl is not None else '-'}",
                ))
    for p in sorted(glob.glob(r"E:\qwen4_maple\logs\*.json")):
        try:
            j = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        bn = os.path.basename(p)
        if "tech_agent" in bn and "acc_pct" in j:
            cats = j.get("by_category") or {}
            rows.append((
                j["acc_pct"],
                bn.replace(".json", ""),
                f"TechAgent={j['passed']}/{j['n']} ({j['acc_pct']}%)",
                f"tool={cats.get('tool_use',{}).get('acc_pct','-')}% plan={cats.get('planning',{}).get('acc_pct','-')}% find={cats.get('needle_find',{}).get('acc_pct','-')}% res={cats.get('research',{}).get('acc_pct','-')}%",
            ))
        elif "metrics" in j and ("eval_qwen4_" in bn or "bakeoff_" in bn):
            m = j["metrics"]
            he = (m.get("humaneval") or {}).get("pass_at_1_pct")
            gsm = (m.get("gsm8k") or {}).get("acc_pct")
            ppl = (m.get("wikitext2_ppl") or {}).get("ppl")
            if he is not None or gsm is not None:
                rows.append((
                    (he or 0.0) * 0.5 + (gsm or 0.0) * 0.5,
                    bn.replace(".json", ""),
                    f"HE={he}% GSM={gsm}%",
                    f"WT2_PPL={ppl if ppl is not None else '-'}",
                ))
    rows.sort(reverse=True, key=lambda x: x[0])
    out = [f"\n\x1b[1;38;5;226m=== {title} ==={C_RESET}"]
    for rank, (_, name, main_s, sub_s) in enumerate(rows[:15], 1):
        rc = "\x1b[1;38;5;220m" if rank == 1 else ("\x1b[38;5;84m" if rank <= 3 else ("\x1b[38;5;51m" if rank <= 8 else "\x1b[38;5;245m"))
        out.append(f"  {rc}#{rank:2d} | {name:46s} | {main_s:28s}{C_RESET} | {C_NOTE}{sub_s}{C_RESET}")
    _emit("\n".join(out) + "\n")
