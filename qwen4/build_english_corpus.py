"""
Build an English-only, zero-contamination general-purpose calibration corpus for Qwen4-35B-A3B.

Kills all multilingual text so expert budget focuses 100% on broad English capabilities:
  1. English Prose & World Knowledge (WikiText-2 train split)
  2. Broad Academic & STEM Knowledge (MMLU auxiliary_train split)
  3. Multi-Step Math & Quantitative Reasoning (GSM8K train split)
  4. Software Engineering & Algorithmic Coding (MBPP train + systems/SQL code)
  5. Scientific & Deductive Reasoning (ARC-Challenge train split)
  6. Tool Calling & Structured JSON Extraction (Qwen4 <tools> / <tool_call> schema)

Enforces strict zero-contamination against all evaluation benchmarks:
  - 0 overlapping 8-word n-grams
  - 0 overlapping 50-character normalized substrings
"""

import json
import os
import random
import re
import pyarrow.parquet as pq

ED_OLD = r"C:\Users\amans\.gemini\antigravity\brain\6a0067ca-8615-42cc-948d-72d2d8f5f3dc\scratch\eval_data"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ED_NEW = os.path.join(BASE_DIR, "data")
OUT_CORPUS = os.path.join(BASE_DIR, "calibration_corpus_qwen4_english.txt")
OUT_REPORT = os.path.join(BASE_DIR, "data", "contamination_report_english.json")

import sys
sys.path.insert(0, BASE_DIR)
from build_general_corpus import (
    CODE_EXTRA_CLEAN,
    TOOL_CALL_CLEAN,
    _char_50grams_dense,
    _word_8grams,
    fmt_qwen4_chat,
    is_clean,
    load_eval_fingerprints,
)


def main():
    rng = random.Random(42)
    ngrams_by_bench, sub50_by_bench, all_ngrams, all_sub50 = load_eval_fingerprints()
    print(f"[*] Loaded eval fingerprints for {len(ngrams_by_bench)} splits")

    # 1. WikiText-2 train prose paragraphs
    wt_rows = pq.read_table(os.path.join(ED_OLD, "wikitext2_train.parquet")).to_pylist()
    prose_pool, cur = [], []
    for r in wt_rows:
        t = (r["text"] or "").strip()
        if not t or t.startswith("="):
            if cur:
                joined = " ".join(cur)
                if 200 <= len(joined) <= 1400 and is_clean(joined, all_ngrams, all_sub50):
                    prose_pool.append(joined)
                cur = []
        else:
            cur.append(t)
    rng.shuffle(prose_pool)

    # 2. MMLU auxiliary_train
    mmlu_pool = []
    p_aux = os.path.join(ED_NEW, "mmlu_aux_train.parquet")
    if os.path.exists(p_aux):
        aux_rows = pq.read_table(p_aux).to_pylist()
        rng.shuffle(aux_rows)
        letters = ["A", "B", "C", "D"]
        for r in aux_rows[:3500]:
            q = (r.get("question") or "").strip()
            ch = r.get("choices") or []
            ans_idx = r.get("answer")
            if not q or len(ch) != 4 or ans_idx not in (0, 1, 2, 3):
                continue
            opts = "\n".join(f"{letters[i]}) {ch[i]}" for i in range(4))
            usr = f"Answer this multiple-choice question accurately.\n\n{q}\n{opts}"
            ans = f"The correct option is {letters[ans_idx]}) {ch[ans_idx]}."
            sample = fmt_qwen4_chat(usr, ans, think=None)
            if is_clean(usr + " " + ans, all_ngrams, all_sub50):
                mmlu_pool.append(sample)
                if len(mmlu_pool) >= 40:
                    break

    # 3. GSM8K train
    gsm_rows = [json.loads(ln) for ln in open(os.path.join(ED_OLD, "gsm8k_train.jsonl"), encoding="utf-8") if ln.strip()]
    rng.shuffle(gsm_rows)
    math_pool = []
    for r in gsm_rows[:500]:
        q = r["question"].strip()
        a_clean = re.sub(r"<<[^<>]*>>", "", r["answer"]).strip()
        if not is_clean(q + " " + a_clean, all_ngrams, all_sub50):
            continue
        parts = a_clean.split("####")
        reasoning = parts[0].strip()
        final_ans = f"#### {parts[1].strip()}" if len(parts) > 1 else a_clean
        use_think = (len(math_pool) % 2 == 0)
        sample = fmt_qwen4_chat(
            f"Solve step by step and end with '#### <number>'.\n\n{q}",
            f"{reasoning}\n{final_ans}" if use_think else a_clean,
            think=reasoning[:280] if use_think else None,
        )
        math_pool.append(sample)
        if len(math_pool) >= 32:
            break

    # 4. MBPP train + systems/SQL snippets
    mb_rows = pq.read_table(os.path.join(ED_OLD, "mbpp_san_train.parquet")).to_pylist()
    rng.shuffle(mb_rows)
    code_pool = list(CODE_EXTRA_CLEAN)
    for r in mb_rows:
        pr = r["prompt"].strip()
        cd = r["code"].strip()
        if not is_clean(pr + "\n" + cd, all_ngrams, all_sub50):
            continue
        use_think = (len(code_pool) % 2 == 1)
        sample = fmt_qwen4_chat(
            f"Write a clean Python solution:\n{pr}",
            f"```python\n{cd}\n```",
            think="Plan helper logic, edge cases, and return type cleanly." if use_think else None,
        )
        code_pool.append(sample)
        if len(code_pool) >= 28:
            break

    # 5. ARC-Challenge train
    arc_pool = []
    p_arct = os.path.join(ED_NEW, "arc_c_train.parquet")
    if os.path.exists(p_arct):
        arc_rows = pq.read_table(p_arct).to_pylist()
        rng.shuffle(arc_rows)
        for r in arc_rows:
            q = (r.get("question") or "").strip()
            ch = r.get("choices") or {}
            labels = ch.get("label") or []
            texts = ch.get("text") or []
            key = str(r.get("answerKey") or "").strip()
            if not q or not labels or key not in labels:
                continue
            ans_txt = texts[labels.index(key)]
            opts = "\n".join(f"{lb}) {tx}" for lb, tx in zip(labels, texts))
            usr = f"Use scientific reasoning to choose the best answer.\n\n{q}\n{opts}"
            ans = f"Final Answer: {key}) {ans_txt}"
            if is_clean(usr + " " + ans, all_ngrams, all_sub50):
                arc_pool.append(fmt_qwen4_chat(usr, ans, think="Evaluate physical or biological principles behind each choice."))
            if len(arc_pool) >= 26:
                break

    tool_pool = [s for s in TOOL_CALL_CLEAN if is_clean(s, all_ngrams, all_sub50)]

    domains = {
        "prose_wiki_train": prose_pool[:26],
        "mmlu_aux_train": mmlu_pool[:34],
        "math_gsm8k_train": math_pool[:28],
        "code_mbpp_train": code_pool[:26],
        "reasoning_arc_train": arc_pool[:24],
        "tools_json_clean": tool_pool,
    }
    ordered_chunks = []
    max_len = max(len(v) for v in domains.values())
    for i in range(max_len):
        for dname, items in domains.items():
            if i < len(items):
                ordered_chunks.append((dname, items[i]))

    corpus_text = "\n".join(txt.strip() for _, txt in ordered_chunks) + "\n"
    with open(OUT_CORPUS, "w", encoding="utf-8") as f:
        f.write(corpus_text)

    c8_corpus = _word_8grams(corpus_text)
    c50_corpus = _char_50grams_dense(corpus_text)
    report = {
        "output_corpus": OUT_CORPUS,
        "total_bytes": len(corpus_text.encode("utf-8")),
        "total_chars": len(corpus_text),
        "domain_counts": {k: len(v) for k, v in domains.items()},
        "domain_bytes": {k: sum(len(x.encode("utf-8")) for x in v) for k, v in domains.items()},
        "contamination_checks": {},
    }
    for bname in ngrams_by_bench:
        g_hits = len(c8_corpus & ngrams_by_bench[bname])
        s_hits = len(c50_corpus & sub50_by_bench[bname])
        report["contamination_checks"][bname] = {"8gram_hits": g_hits, "50char_hits": s_hits}
        assert g_hits == 0 and s_hits == 0, f"CONTAMINATION DETECTED in {bname}: 8g={g_hits}, 50c={s_hits}"

    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[+] Wrote {OUT_CORPUS}: {report['total_bytes']:,} bytes across {len(ordered_chunks)} English items")
    for k, b in report["domain_bytes"].items():
        print(f"    {k:22s}: {b:6,d} B ({b/report['total_bytes']*100:5.1f}%) [{report['domain_counts'][k]} items]")
    print("[+] ZERO-CONTAMINATION ENGLISH CORPUS VERIFIED!")


if __name__ == "__main__":
    main()
