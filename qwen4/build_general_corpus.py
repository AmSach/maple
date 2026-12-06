"""
Build a balanced, broad general-purpose, zero-contamination calibration corpus for Qwen4-35B-A3B.

Covers 7 general domains (interleaved across chunks so every calibration window sees balanced routing):
  1. English Prose & World Knowledge (WikiText-2 train split)
  2. Broad Academic & STEM Knowledge (MMLU auxiliary_train split)
  3. Multi-Step Math & Quantitative Reasoning (GSM8K train split + clean math)
  4. Software Engineering & Algorithmic Coding (MBPP train split + multi-lang systems snippets)
  5. Scientific & Deductive Reasoning (ARC-Challenge train split + logic)
  6. Multilingual General Understanding (ZH, JA, FR, DE, ES, HI, KO clean passages)
  7. Tool Calling & Structured JSON Extraction (Qwen4 <tools> / <tool_call> schema)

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
OUT_CORPUS = os.path.join(BASE_DIR, "calibration_corpus_qwen4_general.txt")
OUT_REPORT = os.path.join(BASE_DIR, "data", "contamination_report.json")


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def _word_8grams(s: str) -> set[tuple[str, ...]]:
    toks = re.findall(r"\w+", s.lower())
    if len(toks) < 8:
        return set()
    return {tuple(toks[i : i + 8]) for i in range(len(toks) - 7)}


def _char_50grams(s: str) -> set[str]:
    ns = _norm_ws(s)
    if len(ns) < 50:
        return set()
    return {ns[i : i + 50] for i in range(0, len(ns) - 49, 10)}


def _char_50grams_dense(s: str) -> set[str]:
    ns = _norm_ws(s)
    if len(ns) < 50:
        return set()
    return {ns[i : i + 50] for i in range(0, len(ns) - 49)}


def load_eval_fingerprints() -> tuple[dict[str, set], dict[str, set], set[tuple[str, ...]], set[str]]:
    eval_texts: dict[str, list[str]] = {}

    # 1. HumanEval
    eval_texts["HumanEval"] = [
        json.loads(ln)["prompt"]
        for ln in open(os.path.join(ED_OLD, "HumanEval.jsonl"), encoding="utf-8")
        if ln.strip()
    ]
    # 2. GSM8K test
    eval_texts["GSM8K_test"] = [
        json.loads(ln)["question"] + " " + json.loads(ln)["answer"]
        for ln in open(os.path.join(ED_OLD, "gsm8k_test.jsonl"), encoding="utf-8")
        if ln.strip()
    ]
    # 3. WikiText-2 raw test
    wt_raw = open(os.path.join(ED_OLD, "wikitext2_raw_test.txt"), encoding="utf-8").read()
    eval_texts["WikiText2_test"] = [ln for ln in wt_raw.splitlines() if len(ln.strip()) > 30]
    # 4. MBPP test
    mb_t = pq.read_table(os.path.join(ED_OLD, "mbpp_san_test.parquet")).to_pylist()
    eval_texts["MBPP_test"] = [r["prompt"] + "\n" + r["code"] for r in mb_t]
    # 5. MGSM all 5 langs
    mgsm_rows = []
    for lg in ("de", "es", "fr", "ja", "zh"):
        for ln in open(os.path.join(ED_OLD, f"mgsm_{lg}.tsv"), encoding="utf-8"):
            if "\t" in ln:
                mgsm_rows.append(ln.split("\t")[0])
    eval_texts["MGSM_test"] = mgsm_rows
    # 6. MMLU dev + test
    for sp in ("dev", "test"):
        p = os.path.join(ED_NEW, f"mmlu_{sp}.parquet")
        if os.path.exists(p):
            tb = pq.read_table(p).to_pylist()
            eval_texts[f"MMLU_{sp}"] = [r["question"] + " " + " ".join(r["choices"]) for r in tb]
    # 7. ARC-Challenge test
    p_arc = os.path.join(ED_NEW, "arc_c_test.parquet")
    if os.path.exists(p_arc):
        tb = pq.read_table(p_arc).to_pylist()
        eval_texts["ARC_Challenge_test"] = [
            r["question"] + " " + " ".join(r["choices"]["text"]) for r in tb
        ]
    # 8. MMLU-Pro test
    p_mp = os.path.join(ED_NEW, "mmlu_pro_test.parquet")
    if os.path.exists(p_mp):
        tb = pq.read_table(p_mp).to_pylist()
        eval_texts["MMLU_Pro_test"] = [r["question"] + " " + " ".join(r["options"]) for r in tb]

    ngrams_by_bench = {}
    sub50_by_bench = {}
    all_ngrams = set()
    all_sub50 = set()
    for bname, txts in eval_texts.items():
        gset: set[tuple[str, ...]] = set()
        cset: set[str] = set()
        for t in txts:
            gset.update(_word_8grams(t))
            cset.update(_char_50grams(t))
        ngrams_by_bench[bname] = gset
        sub50_by_bench[bname] = cset
        all_ngrams.update(gset)
        all_sub50.update(cset)
    return ngrams_by_bench, sub50_by_bench, all_ngrams, all_sub50


def is_clean(text: str, all_ngrams: set, all_sub50: set) -> bool:
    if _word_8grams(text) & all_ngrams:
        return False
    if _char_50grams_dense(text) & all_sub50:
        return False
    return True


def fmt_qwen4_chat(user: str, assistant: str, think: str | None = None, system: str | None = None) -> str:
    effort = "low" if think is not None else "off"
    sys_txt = f"Reasoning effort is set to {effort}."
    if system:
        sys_txt += "\n\n" + system
    body = f"<think>{think}</think>{assistant}" if think is not None else f"<think></think>{assistant}"
    return (
        f"<|im_start|>system\n{sys_txt}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n{body}<|im_end|>\n"
    )


MULTILINGUAL_CLEAN = [
    (
        "Expliquez brièvement le principe de conservation de la quantité de mouvement et donnez un exemple courant.",
        "La quantité de mouvement totale d'un système isolé reste constante en l'absence de forces extérieures nettes ($\\sum \\vec{p} = \\text{constante}$). Par exemple, lorsque deux patineurs sur glace se poussent mutuellement depuis le repos, ils partent dans des directions opposées avec des vitesses inversement proportionnelles à leurs masses.",
        "Définir un système isolé, écrire p = mv, illustrer avec des patineurs sur glace.",
    ),
    (
        "Erklären Sie den Unterschied zwischen einem Prozess und einem Thread in modernen Betriebssystemen.",
        "Ein Prozess besitzt einen eigenen isolierten virtuellen Adressraum, Dateideskriptoren und Systemressourcen. Mehrere Threads innerhalb desselben Prozesses teilen sich diesen Adressraum und den Heap, verfügen jedoch über jeweils eigene Ausführungsregister und einen eigenen Stack, wodurch Kontextwechsel schneller sind, aber Synchronisation über Mutexe oder Atomics erforderlich wird.",
        "Adressraumisolation beim Prozess versus gemeinsamer Speicher und eigener Stack bei Threads.",
    ),
    (
        "Resume en tres puntos por qué los árboles B+ son ideales para índices en bases de datos relacionales.",
        "1. Alto factor de ramificación: cada nodo almacena cientos de claves, manteniendo la profundidad del árbol entre 3 y 4 niveles incluso con millones de filas.\n2. Lecturas de rango eficientes: todas las claves y punteros a datos residen en las hojas enlazadas secuencialmente.\n3. Alineación con páginas de disco: el tamaño de cada nodo coincide con bloques de 4 KB o 16 KB, minimizando operaciones de E/S.",
        "Factor de ramificación, hojas enlazadas para rangos, y alineación con páginas de disco.",
    ),
    (
        "请用简洁的语言解释什么是混合专家模型（MoE），以及它为何能降低推理成本。",
        "混合专家模型（Mixture-of-Experts, MoE）将前馈网络拆分为多个独立的专家子网络，并由门控路由器为每个输入词元动态选择少数几个专家参与计算。虽然总参数量很大，但每个词元只激活极小比例的参数，因此在保持大容量知识表达的同时显著减少了单步浮点运算量。",
        "对比总参数量与单次激活参数量，说明路由器的稀疏选择机制。",
    ),
    (
        "分散システムにおけるCAP定理について簡潔に説明してください。",
        "CAP定理によれば、ネットワーク分断（Partition Tolerance）が発生した分散データストアは、線形化可能な一貫性（Consistency）とすべての非障害ノードからの応答可能性（Availability）を同時に満たすことはできません。実運用では障害時の挙動としてCP型かAP型かを設計要件に応じて選択します。",
        "分断耐性を前提として一貫性と可用性のトレードオフを整理する。",
    ),
    (
        "प्रकाश संश्लेषण (Photosynthesis) की प्रक्रिया का संक्षिप्त विवरण दें।",
        "प्रकाश संश्लेषण वह जैव-रासायनिक प्रक्रिया है जिसमें हरे पौधे, शैवाल और कुछ जीवाणु क्लोरोफिल की सहायता से सूर्य के प्रकाश की ऊर्जा का उपयोग करके कार्बन डाइऑक्साइड ($CO_2$) और जल ($H_2O$) को ग्लूकोज ($C_6H_{12}O_6$) तथा ऑक्सीजन ($O_2$) में परिवर्तित करते हैं।",
        "मुख्य अभिकारक, क्लोरोफिल की भूमिका और उत्पाद स्पष्ट करें।",
    ),
    (
        "데이터베이스 트랜잭션의 ACID 속성 네 가지를 간단히 정리해 주세요.",
        "1. 원자성(Atomicity): 트랜잭션의 모든 연산이 전부 성공하거나 전부 롤백됩니다.\n2. 일관성(Consistency): 트랜잭션 전후로 데이터베이스의 무결성 제약 조건이 유지됩니다.\n3. 격리성(Isolation): 동시에 실행되는 트랜잭션이 서로의 중간 상태에 간섭하지 않습니다.\n4. 지속성(Durability): 커밋된 결과는 시스템 장애가 발생해도 영구히 보존됩니다.",
        None,
    ),
]

TOOL_CALL_CLEAN = [
    fmt_qwen4_chat(
        "Check the current weather in Tokyo in Celsius.",
        '<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>',
        think="The user wants weather in Tokyo in Celsius. Call get_weather with city='Tokyo' and unit='celsius'.",
        system='# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{"type": "function", "function": {"name": "get_weather", "description": "Fetch current weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>',
    ),
    fmt_qwen4_chat(
        "Extract the product name, price in USD, and stock count as strict JSON: 'The Ergonomic Split Keyboard v3 costs $189.50 and we currently have 42 units in warehouse B.'",
        '```json\n{\n  "product_name": "Ergonomic Split Keyboard v3",\n  "price_usd": 189.5,\n  "stock_count": 42,\n  "warehouse": "B"\n}\n```',
        think=None,
    ),
    fmt_qwen4_chat(
        "Search our repository logs for failed migrations in the last 24 hours.",
        '<tool_call>\n<function=query_logs>\n<parameter=service>\nmigrations\n</parameter>\n<parameter=status>\nfailed\n</parameter>\n<parameter=hours>\n24\n</parameter>\n</function>\n</tool_call>',
        think="Call query_logs filtered to service='migrations', status='failed', hours=24.",
        system='# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{"type": "function", "function": {"name": "query_logs", "description": "Search service logs", "parameters": {"type": "object", "properties": {"service": {"type": "string"}, "status": {"type": "string"}, "hours": {"type": "integer"}}, "required": ["service"]}}}\n</tools>',
    ),
    fmt_qwen4_chat(
        "Compare SQLite WAL mode vs rollback journal mode for a local desktop app with concurrent readers and one writer.",
        "WAL (Write-Ahead Logging) mode appends changes to a separate `-wal` file rather than overwriting the main database pages in place. Readers continue reading a consistent snapshot from the main file + prior WAL frames without blocking the single writer, and the writer does not block readers. In contrast, the default rollback journal locks out readers while flushing dirty pages during commit. For desktop telemetry or chat histories with concurrent UI reads and background writes, `PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;` significantly lowers read tail latency.",
        think=None,
    ),
]

CODE_EXTRA_CLEAN = [
    fmt_qwen4_chat(
        "Write a thread-safe LRU cache in Python 3.12 using collections.OrderedDict and threading.RLock.",
        "```python\nfrom collections import OrderedDict\nimport threading\nfrom typing import Generic, TypeVar\n\nK = TypeVar(\"K\")\nV = TypeVar(\"V\")\n\nclass ThreadSafeLRU(Generic[K, V]):\n    def __init__(self, capacity: int) -> None:\n        if capacity <= 0:\n            raise ValueError(\"capacity must be positive\")\n        self.capacity = capacity\n        self._lock = threading.RLock()\n        self._cache: OrderedDict[K, V] = OrderedDict()\n\n    def get(self, key: K) -> V | None:\n        with self._lock:\n            if key not in self._cache:\n                return None\n            self._cache.move_to_end(key)\n            return self._cache[key]\n\n    def put(self, key: K, value: V) -> None:\n        with self._lock:\n            if key in self._cache:\n                self._cache.move_to_end(key)\n            self._cache[key] = value\n            if len(self._cache) > self.capacity:\n                self._cache.popitem(last=False)\n```",
        think="Use OrderedDict for O(1) move_to_end and popitem(last=False), guarded by RLock.",
    ),
    fmt_qwen4_chat(
        "Write a SQL query using a window function to find the top 2 highest-paid employees per department.",
        "```sql\nWITH ranked AS (\n    SELECT\n        employee_id,\n        department_id,\n        salary,\n        DENSE_RANK() OVER (PARTITION BY department_id ORDER BY salary DESC) AS rnk\n    FROM employees\n)\nSELECT employee_id, department_id, salary\nFROM ranked\nWHERE rnk <= 2;\n```",
        think=None,
    ),
]


def main():
    rng = random.Random(42)
    ngrams_by_bench, sub50_by_bench, all_ngrams, all_sub50 = load_eval_fingerprints()
    print(f"[*] Loaded eval fingerprints for {len(ngrams_by_bench)} splits: {list(ngrams_by_bench.keys())}")

    # 1. WikiText-2 train prose paragraphs
    wt_rows = pq.read_table(os.path.join(ED_OLD, "wikitext2_train.parquet")).to_pylist()
    prose_pool = []
    cur = []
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

    # 2. MMLU auxiliary_train (academic / STEM / humanities / law / medicine)
    mmlu_pool = []
    p_aux = os.path.join(ED_NEW, "mmlu_aux_train.parquet")
    if os.path.exists(p_aux):
        aux_rows = pq.read_table(p_aux).to_pylist()
        rng.shuffle(aux_rows)
        letters = ["A", "B", "C", "D"]
        for r in aux_rows[:2500]:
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
                if len(mmlu_pool) >= 45:
                    break

    # 3. GSM8K train (multi-step math)
    gsm_rows = [json.loads(ln) for ln in open(os.path.join(ED_OLD, "gsm8k_train.jsonl"), encoding="utf-8") if ln.strip()]
    rng.shuffle(gsm_rows)
    math_pool = []
    for r in gsm_rows[:400]:
        q = r["question"].strip()
        a_clean = re.sub(r"<<[^<>]*>>", "", r["answer"]).strip()
        if not is_clean(q + " " + a_clean, all_ngrams, all_sub50):
            continue
        parts = a_clean.split("####")
        reasoning = parts[0].strip()
        final_ans = f"#### {parts[1].strip()}" if len(parts) > 1 else a_clean
        use_think = (len(math_pool) % 2 == 0)
        if use_think:
            sample = fmt_qwen4_chat(
                f"Solve step by step and end with '#### <number>'.\n\n{q}",
                f"{reasoning}\n{final_ans}",
                think=reasoning[:280],
            )
        else:
            sample = fmt_qwen4_chat(
                f"Solve step by step and end with '#### <number>'.\n\n{q}",
                a_clean,
                think=None,
            )
        math_pool.append(sample)
        if len(math_pool) >= 35:
            break

    # 4. MBPP train (Python coding)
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
        if len(code_pool) >= 24:
            break

    # 5. ARC-Challenge train (scientific reasoning)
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
            if len(arc_pool) >= 25:
                break

    # 6. Multilingual clean
    multi_pool = [fmt_qwen4_chat(u, a, think=th) for u, a, th in MULTILINGUAL_CLEAN if is_clean(u + " " + a, all_ngrams, all_sub50)]

    # 7. Tool/JSON clean
    tool_pool = [s for s in TOOL_CALL_CLEAN if is_clean(s, all_ngrams, all_sub50)]

    # Interleave domains into balanced cycles targeting ~48-55 KB (~13k-16k tokens, ~26-32 chunks of 512 tokens)
    prose_selected = prose_pool[:24]
    domains = {
        "prose_wiki_train": prose_selected,
        "mmlu_aux_train": mmlu_pool[:28],
        "math_gsm8k_train": math_pool[:24],
        "code_mbpp_train": code_pool[:22],
        "reasoning_arc_train": arc_pool[:20],
        "multilingual_clean": multi_pool,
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

    # Final exhaustive contamination verification on the assembled file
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

    print(f"[+] Wrote {OUT_CORPUS}: {report['total_bytes']:,} bytes across {len(ordered_chunks)} items")
    print("[+] Domain byte breakdown:")
    for k, b in report["domain_bytes"].items():
        print(f"    {k:22s}: {b:6,d} B ({b/report['total_bytes']*100:5.1f}%) [{report['domain_counts'][k]} items]")
    print("[+] ZERO-CONTAMINATION VERIFIED (0 8-gram hits, 0 50-char hits across all eval splits)!")


if __name__ == "__main__":
    main()
