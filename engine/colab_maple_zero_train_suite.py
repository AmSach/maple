"""Zero-Training Multi-Corpus, Multi-Benchmark MoE Pruning Suite (`OLMoE-1B-7B`).

Strictly ZERO gradient steps, ZERO retraining, ZERO extra parameters, ZERO slower inference.
Every surviving expert tensor stays physically identical in shape (`[32, ...]`, exact 50% pruning).

Compares across 3 distinct 13-gram-decontaminated calibration corpora (`mixed`, `code`, `prose`):
  - `unpruned_64e` (full ceiling)
  - `reap_mean` (Cerebras ICLR 2026)
  - `hope_unsigned_slsqp` (awslabs/HOPE arXiv:2609.18916)
  - `maple_v2_simultaneous` (exact signed Gram, zero compensation)
  - `maple_v2_plus_alpha` (simultaneous + closed-form post-deletion scalar `alpha_e`)
  - `maple_v2_plus_gs` (simultaneous + closed-form damped Gauss-Seidel `down_proj` Ridge)
  - `maple_seq_local_gs` (GPTQ-style sequential drifted inputs + local 64E target + GS Ridge)
  - `maple_seq_align_alpha` (sequential + cross-layer teacher-residual align + scalar `alpha_e`)
  - `maple_seq_align_gs` (sequential + cross-layer teacher-residual align + GS Ridge)
  - `maple_seq_twin_gs` (sequential + twin cosine merge init + GS Ridge)

Evaluates every pruned model on:
  - WikiText-2 `test` PPL (40 x 256 = 10,240 tokens)
  - Held-out Code, Math, and Prose PPL + KLD + Top-1 (separate domains!)
  - Standardized zero-shot MCQ (`lm-eval` log-likelihood accuracy):
    ARC-Easy (200), ARC-Challenge (200), HellaSwag (150), PIQA (200), WinoGrande (200), BoolQ (200)
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from maple_baselines_hope import build_hope_unsigned_f_matrix, solve_hope_slsqp_qp
from maple_seq_compensate import (
    SequentialCompConfig,
    find_dropped_expert_twins,
    solve_down_proj_gauss_seidel_updates,
    solve_post_deletion_alpha_scales,
)
from maple_v2_solver import LayerProfileStats, solve_layer_pruning


def log_message(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC] {message}", flush=True)


def _norm_words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def build_forbidden_13grams(eval_texts: Sequence[str]) -> set[tuple[str, ...]]:
    forbidden: set[tuple[str, ...]] = set()
    for text in eval_texts:
        words = _norm_words(text)
        for idx in range(max(0, len(words) - 12)):
            forbidden.add(tuple(words[idx : idx + 13]))
    return forbidden


def _is_decontaminated(text: str, forbidden: set[tuple[str, ...]]) -> bool:
    words = _norm_words(text)
    if len(words) < 25:
        return False
    for idx in range(0, max(0, len(words) - 12), 4):
        if tuple(words[idx : idx + 13]) in forbidden:
            return False
    return True


def load_eval_suite(tokenizer: Any) -> Dict[str, Any]:
    """Load held-out WikiText-2 test, Code/Math/Prose windows, and 6 zero-shot MCQ suites."""
    from datasets import load_dataset

    wt_test_rows = list(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test"))
    wt_test_text = "\n\n".join(str(r["text"]) for r in wt_test_rows if len(str(r["text"]).strip()) > 0)
    wt_ids = tokenizer.encode(wt_test_text, add_special_tokens=False)
    wt_windows = [wt_ids[i : i + 256] for i in range(0, min(len(wt_ids) - 256, 40 * 256), 256)]

    # Build separate held-out domain splits (tail offsets disjoint from calibration prefixes).
    domain_windows: Dict[str, List[List[int]]] = {}
    code_rows = list(load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train[400:460]"))
    math_rows = list(load_dataset("openai/gsm8k", "main", split="test[:80]"))
    prose_rows = list(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation"))

    def _pack(texts: Sequence[str], cap: int) -> List[List[int]]:
        buf: List[int] = []
        wins: List[List[int]] = []
        for t in texts:
            if len(t) < 80:
                continue
            buf.extend(tokenizer.encode(t[:3000], add_special_tokens=False))
            if tokenizer.eos_token_id is not None:
                buf.append(int(tokenizer.eos_token_id))
            while len(buf) >= 256:
                wins.append(buf[:256])
                buf = buf[256:]
                if len(wins) >= cap:
                    return wins
        return wins

    domain_windows["code"] = _pack([f"{r.get('instruction','')}\n\n```python\n{r.get('output','')}\n```" for r in code_rows], 12)
    domain_windows["math"] = _pack([f"Question: {r['question']}\nSolution: {r['answer']}" for r in math_rows], 12)
    domain_windows["prose"] = _pack([str(r["text"]) for r in prose_rows if len(str(r["text"])) > 150], 12)

    # Zero-shot MCQ benchmarks (exact prompt + choice continuation log-likelihood).
    mcq_tasks: Dict[str, List[Tuple[str, List[str], int]]] = {}
    eval_raw_texts: List[str] = [str(r["text"]) for r in wt_test_rows if len(str(r["text"])) > 100]

    def _load_arc(subset: str, cap: int, key: str) -> None:
        ds = load_dataset("allenai/ai2_arc", subset, split=f"test[:{cap}]")
        items = []
        for r in ds:
            labels = list(r["choices"]["label"])
            texts = list(r["choices"]["text"])
            if r["answerKey"] not in labels:
                continue
            gold = labels.index(r["answerKey"])
            prompt = f"Question: {r['question']}\nAnswer:"
            eval_raw_texts.append(r["question"])
            items.append((prompt, [f" {t}" for t in texts], gold))
        mcq_tasks[key] = items

    _load_arc("ARC-Easy", 200, "arc_easy")
    _load_arc("ARC-Challenge", 200, "arc_challenge")

    try:
        hs_ds = load_dataset("Rowan/hellaswag", split="validation[:150]")
        hs_items = []
        for r in hs_ds:
            prompt = f"{r['ctx']}"
            choices = [f" {e}" for e in r["endings"]]
            gold = int(r["label"])
            eval_raw_texts.append(prompt)
            hs_items.append((prompt, choices, gold))
        mcq_tasks["hellaswag"] = hs_items
    except (OSError, RuntimeError, ValueError) as exc:
        log_message(f"[eval-load] hellaswag skipped: {exc}")

    try:
        wg_ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation[:200]")
        wg_items = []
        for r in wg_ds:
            sent = r["sentence"]
            if "_" not in sent:
                continue
            prefix, suffix = sent.split("_", 1)
            choices = [f"{r['option1']}{suffix}", f"{r['option2']}{suffix}"]
            gold = int(r["answer"]) - 1
            eval_raw_texts.append(sent)
            wg_items.append((prefix, choices, gold))
        mcq_tasks["winogrande"] = wg_items
    except (OSError, RuntimeError, ValueError) as exc:
        log_message(f"[eval-load] winogrande skipped: {exc}")

    try:
        bq_ds = load_dataset("google/boolq", split="validation[:200]")
        bq_items = []
        for r in bq_ds:
            prompt = f"{r['passage'][:700]}\nQuestion: {r['question']}?\nAnswer:"
            gold = 1 if bool(r["answer"]) else 0
            eval_raw_texts.append(r["question"])
            bq_items.append((prompt, [" no", " yes"], gold))
        mcq_tasks["boolq"] = bq_items
    except (OSError, RuntimeError, ValueError) as exc:
        log_message(f"[eval-load] boolq skipped: {exc}")

    try:
        ob_ds = load_dataset("allenai/openbookqa", "main", split="test[:200]")
        ob_items = []
        for r in ob_ds:
            labels = list(r["choices"]["label"])
            texts = list(r["choices"]["text"])
            if r["answerKey"] not in labels:
                continue
            gold = labels.index(r["answerKey"])
            prompt = f"{r['question_stem']}"
            eval_raw_texts.append(prompt)
            ob_items.append((prompt, [f" {t}" for t in texts], gold))
        mcq_tasks["openbookqa"] = ob_items
    except (OSError, RuntimeError, ValueError) as exc:
        log_message(f"[eval-load] openbookqa skipped: {exc}")

    forbidden = build_forbidden_13grams(eval_raw_texts)
    log_message(
        f"[eval-suite] wt2={len(wt_windows)} | domains={ {k: len(v) for k, v in domain_windows.items()} } "
        f"| mcq={ {k: len(v) for k, v in mcq_tasks.items()} } | 13grams={len(forbidden)}"
    )
    return {
        "wt2_windows": wt_windows,
        "domain_windows": domain_windows,
        "mcq_tasks": mcq_tasks,
        "forbidden_13grams": forbidden,
    }


def build_calibration_corpora(
    tokenizer: Any,
    forbidden: set[tuple[str, ...]],
    num_seqs: int = 80,
    seq_len: int = 256,
) -> Dict[str, List[List[int]]]:
    """Build 3 distinct 13-gram-decontaminated calibration corpora: `mixed`, `code`, `prose`."""
    from datasets import load_dataset

    def _collect(rows_iter: Any, cap: int) -> List[str]:
        docs: List[str] = []
        for raw in rows_iter:
            if raw and len(raw) >= 120 and _is_decontaminated(raw[:4000], forbidden):
                docs.append(raw[:4000])
                if len(docs) >= cap:
                    break
        return docs

    def _pack_exact(docs: Sequence[str], seed: int) -> List[List[int]]:
        rng = np.random.default_rng(seed)
        arr = list(docs)
        rng.shuffle(arr)
        buf: List[int] = []
        wins: List[List[int]] = []
        for d in arr:
            buf.extend(tokenizer.encode(d, add_special_tokens=False))
            if tokenizer.eos_token_id is not None:
                buf.append(int(tokenizer.eos_token_id))
            while len(buf) >= seq_len:
                wins.append(buf[:seq_len])
                buf = buf[seq_len:]
                if len(wins) >= num_seqs:
                    return wins
        return wins

    code_docs = _collect(
        (f"{r.get('instruction','')}\n\n```python\n{r.get('output','')}\n```"
         for r in load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train[:380]")),
        260,
    )
    math_docs = _collect(
        (f"Question: {r['question']}\nSolution: {r['answer']}"
         for r in load_dataset("openai/gsm8k", "main", split="train[:380]")),
        220,
    )
    prose_docs = _collect(
        (str(r["text"]) for r in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train") if len(str(r["text"])) > 200),
        320,
    )
    corpora = {
        "mixed": _pack_exact(code_docs[:120] + math_docs[:120] + prose_docs[:160], seed=42),
        "code": _pack_exact(code_docs, seed=43),
        "prose": _pack_exact(prose_docs, seed=44),
    }
    log_message(f"[corpora] { {k: len(v) for k, v in corpora.items()} } (seq_len={seq_len})")
    return corpora


def evaluate_full_benchmark(
    model: nn.Module,
    tokenizer: Any,
    eval_suite: Dict[str, Any],
    teacher_dom_lp: Optional[Dict[str, List[torch.Tensor]]],
    device: torch.device,
    ppl_batch_size: int = 2,
    mcq_batch_size: int = 4,
) -> Tuple[Dict[str, Any], Optional[Dict[str, List[torch.Tensor]]]]:
    """Evaluate WT2 PPL, domain PPL/KLD/Top-1, and 6 zero-shot MCQ benchmarks (batched for speed)."""
    model.eval()
    start_t = time.time()

    def _eval_windows(wins: Sequence[Sequence[int]], t_lps: Optional[Sequence[torch.Tensor]]) -> Tuple[Dict[str, float], List[torch.Tensor]]:
        nll_sum = 0.0
        kld_sum = 0.0
        top1_sum = 0
        tok_sum = 0
        saved: List[torch.Tensor] = []
        with torch.no_grad():
            for start_i in range(0, len(wins), ppl_batch_size):
                batch_wins = wins[start_i : start_i + ppl_batch_size]
                inp = torch.tensor(batch_wins, dtype=torch.long, device=device)
                logits = model(input_ids=inp).logits[:, :-1, :].float()
                targets = inp[:, 1:]
                log_q = F.log_softmax(logits, dim=-1)
                nll_sum += float(
                    F.nll_loss(log_q.reshape(-1, log_q.shape[-1]), targets.reshape(-1), reduction="sum").item()
                )
                tok_sum += int(targets.numel())
                for b_off in range(len(batch_wins)):
                    g_idx = start_i + b_off
                    lq_row = log_q[b_off]
                    if t_lps is None:
                        saved.append(lq_row.to(torch.float16).cpu())
                        top1_sum += int(targets.shape[1])
                    else:
                        lp = t_lps[g_idx].to(device=device, dtype=torch.float32)
                        kld_sum += float((torch.exp(lp) * (lp - lq_row)).sum().item())
                        top1_sum += int((lp.argmax(dim=-1) == lq_row.argmax(dim=-1)).sum().item())
        mean_nll = nll_sum / max(1, tok_sum)
        return {
            "ppl": round(math.exp(min(mean_nll, 20.0)), 4),
            "kld": round(kld_sum / max(1, tok_sum), 4),
            "top1_pct": round(100.0 * top1_sum / max(1, tok_sum), 2),
        }, saved

    wt2_metrics, _ = _eval_windows(eval_suite["wt2_windows"], None)
    domains_out: Dict[str, Dict[str, float]] = {}
    captured_dom_lp: Dict[str, List[torch.Tensor]] = {}
    for dname, dwins in eval_suite["domain_windows"].items():
        t_ref = None if teacher_dom_lp is None else teacher_dom_lp[dname]
        dm, saved_lp = _eval_windows(dwins, t_ref)
        domains_out[dname] = dm
        if teacher_dom_lp is None:
            captured_dom_lp[dname] = saved_lp

    # Cache tokenized MCQ candidates on eval_suite dict so repeat evaluations skip re-tokenizing.
    tokenized_mcq = eval_suite.get("_tokenized_mcq")
    if tokenized_mcq is None:
        tokenized_mcq = {}
        pad_id = tokenizer.eos_token_id or 0
        for task_name, items in eval_suite["mcq_tasks"].items():
            packed: List[Tuple[int, int, int, List[int]]] = []  # (item_idx, choice_idx, prompt_len, full_ids)
            golds: List[int] = []
            for item_idx, (prompt, choices, gold) in enumerate(items):
                p_ids = tokenizer.encode(prompt, add_special_tokens=False)
                if not p_ids:
                    golds.append(-1)
                    continue
                golds.append(gold)
                for c_idx, ch in enumerate(choices):
                    c_ids = tokenizer.encode(ch, add_special_tokens=False) or [pad_id]
                    packed.append((item_idx, c_idx, len(p_ids), p_ids + c_ids))
            # Sort by sequence length to eliminate padding waste inside batches.
            packed.sort(key=lambda row: len(row[3]))
            tokenized_mcq[task_name] = (packed, golds, len(items))
        eval_suite["_tokenized_mcq"] = tokenized_mcq

    pad_id = tokenizer.eos_token_id or 0
    mcq_out: Dict[str, float] = {}
    mcq_scores: List[float] = []
    with torch.no_grad():
        for task_name, (packed, golds, num_items) in tokenized_mcq.items():
            choice_scores: Dict[int, Dict[int, float]] = {}
            for start_i in range(0, len(packed), mcq_batch_size):
                chunk = packed[start_i : start_i + mcq_batch_size]
                max_len = max(len(row[3]) for row in chunk)
                inp = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
                attn = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
                for b_idx, row in enumerate(chunk):
                    ids = row[3]
                    inp[b_idx, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    attn[b_idx, : len(ids)] = 1
                logits = model(input_ids=inp, attention_mask=attn).logits.float()
                log_p = F.log_softmax(logits, dim=-1)
                for b_idx, (item_idx, c_idx, p_len, ids) in enumerate(chunk):
                    c_len = len(ids) - p_len
                    token_lp = log_p[b_idx, p_len - 1 : p_len - 1 + c_len]
                    targets = inp[b_idx, p_len : p_len + c_len]
                    score = float(token_lp.gather(1, targets.unsqueeze(1)).sum().item()) / max(1, c_len)
                    choice_scores.setdefault(item_idx, {})[c_idx] = score
            correct = 0
            for item_idx, gold in enumerate(golds):
                scores_dict = choice_scores.get(item_idx)
                if gold < 0 or not scores_dict:
                    continue
                pred = max(scores_dict.keys(), key=lambda c: scores_dict[c])
                if pred == gold:
                    correct += 1
            acc = round(100.0 * correct / max(1, num_items), 2)
            mcq_out[task_name] = acc
            mcq_scores.append(acc)

    avg_mcq = round(float(np.mean(mcq_scores)), 2) if mcq_scores else 0.0
    avg_dom_kld = round(float(np.mean([v["kld"] for v in domains_out.values()])), 4)
    avg_dom_ppl = round(float(np.mean([v["ppl"] for v in domains_out.values()])), 4)
    avg_dom_top1 = round(float(np.mean([v["top1_pct"] for v in domains_out.values()])), 2)

    result = {
        "wt2_ppl": wt2_metrics["ppl"],
        "avg_dom_ppl": avg_dom_ppl,
        "avg_dom_kld": avg_dom_kld,
        "avg_dom_top1": avg_dom_top1,
        "domains": domains_out,
        "mcq": mcq_out,
        "avg_mcq": avg_mcq,
        "eval_sec": round(time.time() - start_t, 1),
    }
    return result, (captured_dom_lp if teacher_dom_lp is None else None)


def _olmoe_layer_forward_components(
    layer: nn.Module,
    hidden_in: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    causal_mask: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one OLMoE decoder layer returning `(attn_residual_state, moe_norm_in, full_layer_out)`."""
    residual = hidden_in
    norm1 = layer.input_layernorm(hidden_in)
    attn_out, _ = layer.self_attn(
        hidden_states=norm1,
        position_embeddings=(cos, sin),
        attention_mask=causal_mask,
    )
    after_attn = residual + attn_out
    moe_in = layer.post_attention_layernorm(after_attn)
    mlp_out = layer.mlp(moe_in)
    return after_attn, moe_in, after_attn + mlp_out


def _build_position_and_mask(
    model: nn.Module,
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    dummy = torch.zeros(1, seq_len, model.config.hidden_size, device=device, dtype=dtype)
    cos, sin = model.model.rotary_emb(dummy, pos_ids)
    # Explicit upper-triangular additive causal mask for single-layer attention calls.
    causal = torch.full((1, 1, seq_len, seq_len), float("-inf"), device=device, dtype=dtype)
    causal = torch.triu(causal, diagonal=1)
    return cos, sin, causal


def _embed_sequences_cpu(model: nn.Module, cal_seqs: Sequence[Sequence[int]], device: torch.device) -> List[torch.Tensor]:
    out: List[torch.Tensor] = []
    with torch.no_grad():
        for seq in cal_seqs:
            inp = torch.tensor([seq], dtype=torch.long, device=device)
            emb = model.model.embed_tokens(inp)[0].detach().cpu()  # [T, D]
            out.append(emb)
    return out


def _compute_teacher_stream_cpu(
    model: nn.Module,
    cal_seqs: Sequence[Sequence[int]],
    device: torch.device,
    dtype: torch.dtype,
) -> List[List[torch.Tensor]]:
    """Return `teacher_h[layer_idx][seq_idx]` (`[T, D]` FP16 CPU) for layers `0..L`."""
    num_layers = len(model.model.layers)
    seq_len = len(cal_seqs[0])
    cos, sin, causal = _build_position_and_mask(model, seq_len, device, dtype)
    cur_h = _embed_sequences_cpu(model, cal_seqs, device)
    stream: List[List[torch.Tensor]] = [cur_h]
    with torch.no_grad():
        for li in range(num_layers):
            layer = model.model.layers[li]
            nxt_h: List[torch.Tensor] = []
            for h_cpu in cur_h:
                h_gpu = h_cpu.unsqueeze(0).to(device=device, dtype=dtype)
                _, _, h_out = _olmoe_layer_forward_components(layer, h_gpu, cos, sin, causal)
                nxt_h.append(h_out[0].detach().cpu())
            cur_h = nxt_h
            stream.append(cur_h)
    return stream


def _profile_layer_on_inputs(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    num_experts: int,
    top_k: int,
    norm_topk: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[LayerProfileStats, np.ndarray]:
    """Compute exact signed Gram, REAP, Freq, and faithful HOPE F-matrix on arbitrary hidden inputs."""
    gram = torch.zeros(num_experts, num_experts, dtype=torch.float64, device=device)
    hope_s = torch.zeros(num_experts, num_experts, dtype=torch.float64, device=device)
    coselect = torch.zeros(num_experts, num_experts, dtype=torch.float64, device=device)
    counts = torch.zeros(num_experts, dtype=torch.float64, device=device)
    gate_s = torch.zeros(num_experts, dtype=torch.float64, device=device)
    reap_s = torch.zeros(num_experts, dtype=torch.float64, device=device)
    energy = 0.0

    gate_w = layer.mlp.gate.weight.float()
    experts = layer.mlp.experts
    with torch.no_grad():
        for x_cpu in moe_inputs_cpu:
            x = x_cpu.to(device=device, dtype=dtype)
            logits = F.linear(x.float(), gate_w)
            probs = torch.softmax(logits, dim=-1)
            tw, ti = torch.topk(probs, k=top_k, dim=-1, sorted=False)
            if norm_topk:
                tw = tw / (tw.sum(dim=-1, keepdim=True) + 1e-20)
            cur_t, hdim = x.shape
            gated = torch.zeros(cur_t, top_k, hdim, dtype=torch.float32, device=device)
            norms = torch.zeros(cur_t, top_k, dtype=torch.float32, device=device)
            mask = F.one_hot(ti, num_classes=num_experts).permute(2, 1, 0)
            for eid in (mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist():
                kp, tp = torch.where(mask[eid])
                gu = F.linear(x[tp], experts.gate_up_proj[eid])
                g, u = gu.chunk(2, dim=-1)
                raw = F.linear(experts.act_fn(g) * u, experts.down_proj[eid]).float()
                gated[tp, kp] = raw * tw[tp, kp, None]
                norms[tp, kp] = raw.norm(dim=-1)

            lg = torch.bmm(gated, gated.transpose(1, 2)).double()
            ri = ti.unsqueeze(2).expand(cur_t, top_k, top_k).reshape(-1)
            ci = ti.unsqueeze(1).expand(cur_t, top_k, top_k).reshape(-1)
            fp = ri * num_experts + ci
            gram.view(-1).scatter_add_(0, fp, lg.reshape(-1))
            gn = (tw * norms).double()
            hp = (gn.unsqueeze(2) * gn.unsqueeze(1)).reshape(-1)
            hope_s.view(-1).scatter_add_(0, fp, hp)
            coselect.view(-1).scatter_add_(0, fp, torch.ones_like(hp))
            fe = ti.reshape(-1)
            counts.scatter_add_(0, fe, torch.ones_like(fe, dtype=torch.float64))
            gate_s.scatter_add_(0, fe, tw.double().reshape(-1))
            reap_s.scatter_add_(0, fe, gn.reshape(-1))
            energy += float(gated.double().sum(dim=1).pow(2).sum().item())

    g_np = gram.cpu().numpy()
    g_np = 0.5 * (g_np + g_np.T)
    stats = LayerProfileStats(
        layer_idx=0,
        num_passes=1,
        num_experts=num_experts,
        gram=g_np[None, :, :],
        counts=counts.cpu().numpy()[None, :],
        gate_sum=gate_s.cpu().numpy()[None, :],
        reap_mass=reap_s.cpu().numpy()[None, :],
        target_energy=np.asarray([max(energy, 1e-18)], dtype=np.float64),
    )
    hope_f = build_hope_unsigned_f_matrix(hope_s.cpu().numpy(), coselect.cpu().numpy())
    return stats, hope_f


def _compensate_layer_inplace(
    layer: nn.Module,
    moe_inputs_cpu: Sequence[torch.Tensor],
    targets_cpu: Sequence[torch.Tensor],
    keep_indices: List[int],
    orig_gram: np.ndarray,
    top_k: int,
    norm_topk: bool,
    comp_mode: str,
    comp_cfg: SequentialCompConfig,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, float]:
    """Slice one layer to `keep_indices` and apply exact closed-form zero-training compensation."""
    num_kept = len(keep_indices)
    idx_t = torch.tensor(keep_indices, dtype=torch.long, device=device)

    with torch.no_grad():
        old_gate_w = layer.mlp.gate.weight.data
        old_gate_up = layer.mlp.experts.gate_up_proj.data
        old_down = layer.mlp.experts.down_proj.data

        new_gate_w = old_gate_w[idx_t].contiguous()
        new_gate_up = old_gate_up[idx_t].contiguous()
        new_down = old_down[idx_t].contiguous()

        # Optional #4 twin-merge init: blend each dropped expert's down_proj lightly into closest twin.
        if comp_mode == "twin_gs":
            twins = find_dropped_expert_twins(orig_gram, keep_indices)
            orig_to_local = {orig: loc for loc, orig in enumerate(keep_indices)}
            diag_g = np.maximum(np.diag(orig_gram), 1e-12)
            for dropped_idx, twin_orig in twins.items():
                loc = orig_to_local[twin_orig]
                # Blend only when gate_up matches well enough, scaled by relative Gram energy ratio.
                sim = float(orig_gram[dropped_idx, twin_orig] / math.sqrt(diag_g[dropped_idx] * diag_g[twin_orig]))
                if sim > 0.15:
                    w_ratio = min(0.25, 0.25 * math.sqrt(diag_g[dropped_idx] / diag_g[twin_orig]) * sim)
                    new_down[loc].add_((old_down[dropped_idx].float() * w_ratio).to(dtype))

        # Free old parameter before assigning shrunk slice so 14.5 GiB T4 never double-allocates 512 MiB!
        del old_gate_w, old_gate_up, old_down
        layer.mlp.gate.weight = nn.Parameter(new_gate_w)
        layer.mlp.gate.num_experts = num_kept
        layer.mlp.experts.gate_up_proj = nn.Parameter(new_gate_up)
        layer.mlp.experts.down_proj = nn.Parameter(new_down)
        layer.mlp.experts.num_experts = num_kept
        torch.cuda.empty_cache()

        if comp_mode == "none":
            return {"residual_reduction_pct": 0.0}

        if comp_mode == "alpha":
            post_gram = torch.zeros(num_kept, num_kept, dtype=torch.float64, device=device)
            cross_tgt = torch.zeros(num_kept, dtype=torch.float64, device=device)
            for x_cpu, y_cpu in zip(moe_inputs_cpu, targets_cpu):
                x = x_cpu.to(device=device, dtype=dtype)
                y = y_cpu.to(device=device, dtype=torch.float32)
                logits = F.linear(x.float(), new_gate_w.float())
                probs = torch.softmax(logits, dim=-1)
                tw, ti = torch.topk(probs, k=min(top_k, num_kept), dim=-1, sorted=False)
                if norm_topk:
                    tw = tw / (tw.sum(dim=-1, keepdim=True) + 1e-20)
                cur_t, hdim = x.shape
                k_eff = tw.shape[1]
                gated = torch.zeros(cur_t, k_eff, hdim, dtype=torch.float32, device=device)
                mask = F.one_hot(ti, num_classes=num_kept).permute(2, 1, 0)
                for eid in (mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist():
                    kp, tp = torch.where(mask[eid])
                    gu = F.linear(x[tp], new_gate_up[eid])
                    g, u = gu.chunk(2, dim=-1)
                    raw = F.linear(layer.mlp.experts.act_fn(g) * u, new_down[eid]).float()
                    gated[tp, kp] = raw * tw[tp, kp, None]
                lg = torch.bmm(gated, gated.transpose(1, 2)).double()
                ri = ti.unsqueeze(2).expand(cur_t, k_eff, k_eff).reshape(-1)
                ci = ti.unsqueeze(1).expand(cur_t, k_eff, k_eff).reshape(-1)
                post_gram.view(-1).scatter_add_(0, ri * num_kept + ci, lg.reshape(-1))
                dots = (gated * y.unsqueeze(1)).sum(dim=-1).double()
                cross_tgt.scatter_add_(0, ti.reshape(-1), dots.reshape(-1))
            alpha = solve_post_deletion_alpha_scales(post_gram, cross_tgt, comp_cfg)
            scaled_down = (new_down.float() * alpha[:, None, None]).to(dtype)
            layer.mlp.experts.down_proj = nn.Parameter(scaled_down.contiguous())
            return {"mean_alpha": float(alpha.mean().item()), "min_alpha": float(alpha.min().item()), "max_alpha": float(alpha.max().item())}

        # Full closed-form Gauss-Seidel Ridge compensation on surviving `down_proj`.
        all_z: List[List[torch.Tensor]] = [[] for _ in range(num_kept)]
        all_tok: List[List[torch.Tensor]] = [[] for _ in range(num_kept)]
        res_chunks: List[torch.Tensor] = []
        tok_offset = 0
        for x_cpu, y_cpu in zip(moe_inputs_cpu, targets_cpu):
            x = x_cpu.to(device=device, dtype=dtype)
            y = y_cpu.to(device=device, dtype=torch.float32)
            logits = F.linear(x.float(), new_gate_w.float())
            probs = torch.softmax(logits, dim=-1)
            tw, ti = torch.topk(probs, k=min(top_k, num_kept), dim=-1, sorted=False)
            if norm_topk:
                tw = tw / (tw.sum(dim=-1, keepdim=True) + 1e-20)
            cur_t = x.shape[0]
            pruned_out = torch.zeros_like(y)
            mask = F.one_hot(ti, num_classes=num_kept).permute(2, 1, 0)
            for eid in (mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist():
                kp, tp = torch.where(mask[eid])
                gu = F.linear(x[tp], new_gate_up[eid])
                g, u = gu.chunk(2, dim=-1)
                mid = layer.mlp.experts.act_fn(g) * u
                w_pos = tw[tp, kp, None]
                gated_mid = (mid.float() * w_pos).to(torch.float16)
                out_e = F.linear(mid, new_down[eid]).float() * w_pos
                pruned_out.index_add_(0, tp, out_e)
                all_z[eid].append(gated_mid.cpu())
                all_tok[eid].append((tp + tok_offset).cpu())
            res_chunks.append((y - pruned_out).to(torch.float16).cpu())
            tok_offset += cur_t

        z_list = [torch.cat(c, dim=0) if c else torch.zeros(0, new_down.shape[2], dtype=torch.float16) for c in all_z]
        t_list = [torch.cat(c, dim=0) if c else torch.zeros(0, dtype=torch.long) for c in all_tok]
        residuals_cpu = torch.cat(res_chunks, dim=0)
        # Solve on GPU per expert (super fast ~0.04s/layer) keeping full residual buffer in FP32 on CPU/GPU.
        residuals_gpu = residuals_cpu.to(device=device, dtype=torch.float32)
        updated_down, diag = solve_down_proj_gauss_seidel_updates(
            down_proj_weights=new_down,
            gated_mid_activations=z_list,
            token_indices_per_expert=t_list,
            initial_residuals=residuals_gpu,
            config=comp_cfg,
        )
        layer.mlp.experts.down_proj = nn.Parameter(updated_down.contiguous())
        del residuals_gpu, z_list, t_list, res_chunks
        return diag


def save_teacher_layers_to_disk(model: nn.Module, cache_dir: Path) -> List[Path]:
    """Persist unpruned MoE router/expert tensors per layer to SSD (reuses existing cache)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for li, layer in enumerate(model.model.layers):
        layer_path = cache_dir / f"teacher_layer_{li:02d}.pt"
        if not layer_path.exists():
            torch.save(
                {
                    "gate_weight": layer.mlp.gate.weight.detach().cpu(),
                    "gate_up_proj": layer.mlp.experts.gate_up_proj.detach().cpu(),
                    "down_proj": layer.mlp.experts.down_proj.detach().cpu(),
                },
                layer_path,
            )
        paths.append(layer_path)
    return paths


def restore_model_from_disk(
    model: nn.Module,
    teacher_layer_paths: Sequence[Path],
    num_experts_orig: int,
    device: torch.device,
    dtype: torch.dtype,
    force_reload: bool = True,
) -> None:
    """Restore pruned layers in-place from SSD without double-allocating 512 MiB GPU tensors."""
    with torch.no_grad():
        for li, layer in enumerate(model.model.layers):
            cur_e = int(layer.mlp.experts.num_experts)
            if not force_reload and cur_e == num_experts_orig:
                continue
            blob = torch.load(teacher_layer_paths[li], map_location="cpu", weights_only=True)
            same_shape = (
                layer.mlp.experts.gate_up_proj.device == device
                and tuple(layer.mlp.gate.weight.shape) == tuple(blob["gate_weight"].shape)
                and tuple(layer.mlp.experts.gate_up_proj.shape) == tuple(blob["gate_up_proj"].shape)
                and tuple(layer.mlp.experts.down_proj.shape) == tuple(blob["down_proj"].shape)
            )
            if same_shape:
                # Copy straight into existing storage (zero extra GPU allocation).
                layer.mlp.gate.weight.data.copy_(blob["gate_weight"].to(device=device, dtype=dtype))
                layer.mlp.experts.gate_up_proj.data.copy_(blob["gate_up_proj"].to(device=device, dtype=dtype))
                layer.mlp.experts.down_proj.data.copy_(blob["down_proj"].to(device=device, dtype=dtype))
            else:
                # Free pruned parameter storage BEFORE allocating full-size replacement tensor.
                layer.mlp.gate.weight = nn.Parameter(torch.empty(0, device=device, dtype=dtype))
                layer.mlp.experts.gate_up_proj = nn.Parameter(torch.empty(0, device=device, dtype=dtype))
                layer.mlp.experts.down_proj = nn.Parameter(torch.empty(0, device=device, dtype=dtype))
                torch.cuda.empty_cache()
                layer.mlp.gate.weight = nn.Parameter(blob["gate_weight"].to(device=device, dtype=dtype).contiguous())
                layer.mlp.gate.num_experts = num_experts_orig
                layer.mlp.experts.gate_up_proj = nn.Parameter(blob["gate_up_proj"].to(device=device, dtype=dtype).contiguous())
                layer.mlp.experts.down_proj = nn.Parameter(blob["down_proj"].to(device=device, dtype=dtype).contiguous())
                layer.mlp.experts.num_experts = num_experts_orig
            del blob
    gc.collect()
    torch.cuda.empty_cache()


def run_method_build(
    model: nn.Module,
    teacher_layer_paths: Sequence[Path],
    teacher_stream_cpu: List[List[torch.Tensor]],
    cal_seqs: Sequence[Sequence[int]],
    num_experts: int,
    target_k: int,
    top_k: int,
    norm_topk: bool,
    method_spec: Dict[str, Any],
    comp_cfg: SequentialCompConfig,
    device: torch.device,
    dtype: torch.dtype,
    sim_cache: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build one pruned zero-training model, reusing cached simultaneous layer stats when available."""
    t0 = time.time()
    restore_model_from_disk(model, teacher_layer_paths, num_experts, device, dtype)
    num_layers = len(model.model.layers)
    seq_len = len(cal_seqs[0])
    cos, sin, causal = _build_position_and_mask(model, seq_len, device, dtype)

    selector = method_spec["selector"]
    sequential = bool(method_spec["sequential"])
    target_mode = method_spec["target"]  # "local" or "align"
    comp_mode = method_spec["comp"]  # "none", "alpha", "gs", "twin_gs"

    student_h_cpu = _embed_sequences_cpu(model, cal_seqs, device)
    layer_diags: List[Dict[str, float]] = []
    keep_maps: Dict[int, List[int]] = {}

    for li in range(num_layers):
        layer = model.model.layers[li]
        use_sim_cache = (not sequential) and (sim_cache is not None) and (li in sim_cache["stats"])
        if use_sim_cache:
            # Reload ONLY the compact stats + recompute activations cleanly (keeps RAM tiny on 12 GB VMs).
            stats = sim_cache["stats"][li]
            hope_f = sim_cache["hope_f"][li]
            stream_in_cpu = teacher_stream_cpu[li]
            after_attn_cpu = []
            moe_in_cpu = []
            local_targets_cpu = []
            if comp_mode != "none":
                with torch.no_grad():
                    for h_cpu in stream_in_cpu:
                        h_gpu = h_cpu.unsqueeze(0).to(device=device, dtype=dtype)
                        after_attn, moe_in, full_out = _olmoe_layer_forward_components(layer, h_gpu, cos, sin, causal)
                        after_attn_cpu.append(after_attn[0].detach().cpu())
                        moe_in_cpu.append(moe_in[0].detach().cpu())
                        local_targets_cpu.append((full_out - after_attn)[0].detach().cpu())
        else:
            stream_in_cpu = student_h_cpu if sequential else teacher_stream_cpu[li]
            after_attn_cpu = []
            moe_in_cpu = []
            local_targets_cpu = []
            with torch.no_grad():
                for s_idx, h_cpu in enumerate(stream_in_cpu):
                    h_gpu = h_cpu.unsqueeze(0).to(device=device, dtype=dtype)
                    after_attn, moe_in, full_out = _olmoe_layer_forward_components(layer, h_gpu, cos, sin, causal)
                    after_attn_cpu.append(after_attn[0].detach().cpu())
                    moe_in_cpu.append(moe_in[0].detach().cpu())
                    if target_mode == "local":
                        local_targets_cpu.append((full_out - after_attn)[0].detach().cpu())
                    else:
                        t_next = teacher_stream_cpu[li + 1][s_idx].to(device=device, dtype=torch.float32)
                        t_res = t_next - after_attn[0].float()
                        local_targets_cpu.append(t_res.to(torch.float16).cpu())
            stats, hope_f = _profile_layer_on_inputs(layer, moe_in_cpu, num_experts, top_k, norm_topk, device, dtype)
            if (not sequential) and (sim_cache is not None):
                sim_cache["stats"][li] = stats
                sim_cache["hope_f"][li] = hope_f

        if selector == "hope_unsigned_slsqp":
            keep_idx = solve_hope_slsqp_qp(hope_f, num_prune=num_experts - target_k, maxiter=200)[0]
        else:
            keep_idx = solve_layer_pruning(stats, target_experts=target_k, method=selector, normalize_passes=False).keep_indices
        keep_maps[li] = keep_idx

        diag = _compensate_layer_inplace(
            layer=layer,
            moe_inputs_cpu=moe_in_cpu,
            targets_cpu=local_targets_cpu,
            keep_indices=keep_idx,
            orig_gram=stats.gram[0],
            top_k=top_k,
            norm_topk=norm_topk,
            comp_mode=comp_mode,
            comp_cfg=comp_cfg,
            device=device,
            dtype=dtype,
        )
        layer_diags.append(diag)

        if sequential and li + 1 < num_layers:
            next_h_cpu: List[torch.Tensor] = []
            with torch.no_grad():
                for aa_cpu, mi_cpu in zip(after_attn_cpu, moe_in_cpu):
                    mi_gpu = mi_cpu.unsqueeze(0).to(device=device, dtype=dtype)
                    pruned_mlp = layer.mlp(mi_gpu)[0]
                    next_h_cpu.append((aa_cpu.to(device=device, dtype=dtype) + pruned_mlp).detach().cpu())
            student_h_cpu = next_h_cpu
        del after_attn_cpu, moe_in_cpu, local_targets_cpu

    mean_res_drop = float(np.mean([d.get("residual_reduction_pct", 0.0) for d in layer_diags]))
    return {
        "build_sec": round(time.time() - t0, 1),
        "mean_layer_residual_reduction_pct": round(mean_res_drop, 2),
        "keep_maps": keep_maps,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="allenai/OLMoE-1B-7B-0125-Instruct")
    parser.add_argument("--out-dir", default="/content/maple_zero_train")
    parser.add_argument("--num-cal", type=int, default=80)
    parser.add_argument("--prune-frac", type=float, default=0.5)
    parser.add_argument("--matrix-ridge", type=float, default=0.10)
    parser.add_argument("--damping", type=float, default=0.70)
    parser.add_argument("--corpora", default="mixed,code,prose")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "zero_train_report.json"

    device = torch.device("cuda:0")
    cap_major, _ = torch.cuda.get_device_capability(device)
    load_dtype = torch.bfloat16 if cap_major >= 8 else torch.float16
    log_message(f"Loading {args.model_id} in {load_dtype} on {device}...")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=load_dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map={"": 0},
    )
    model.eval()

    num_experts = int(model.config.num_experts)
    top_k = int(model.config.num_experts_per_tok)
    norm_topk = bool(getattr(model.config, "norm_topk_prob", False))
    target_k = int(round(num_experts * (1.0 - args.prune_frac)))

    eval_suite = load_eval_suite(tokenizer)
    corpora = build_calibration_corpora(tokenizer, eval_suite["forbidden_13grams"], num_seqs=args.num_cal, seq_len=256)

    baseline_metrics, teacher_dom_lp = evaluate_full_benchmark(model, tokenizer, eval_suite, None, device)
    log_message(f"BASELINE 64E: WT2={baseline_metrics['wt2_ppl']} | domPPL={baseline_metrics['avg_dom_ppl']} | MCQ={baseline_metrics['avg_mcq']}% {baseline_metrics['mcq']}")

    # Cache unpruned MoE weights on local SSD so standard 12 GiB T4 VMs never run out of host RAM.
    teacher_layer_paths = save_teacher_layers_to_disk(model, out_dir / "teacher_layers")
    log_message(f"[cache] Saved {len(teacher_layer_paths)} unpruned MoE layer files to SSD")

    comp_cfg = SequentialCompConfig(
        alpha_ridge_frac=0.02,
        alpha_min=0.65,
        alpha_max=1.45,
        matrix_ridge_frac=args.matrix_ridge,
        damping=args.damping,
        num_sweeps=2,
        min_tokens_per_expert=16,
        max_relative_delta_norm=0.50,
    )

    methods: List[Dict[str, Any]] = [
        {"name": "reap_mean", "selector": "reap_mean", "sequential": False, "target": "local", "comp": "none"},
        {"name": "hope_unsigned_slsqp", "selector": "hope_unsigned_slsqp", "sequential": False, "target": "local", "comp": "none"},
        {"name": "maple_v2_sim", "selector": "maple_v2_gram", "sequential": False, "target": "local", "comp": "none"},
        {"name": "maple_v2_plus_alpha", "selector": "maple_v2_gram", "sequential": False, "target": "local", "comp": "alpha"},
        {"name": "maple_v2_plus_gs", "selector": "maple_v2_gram", "sequential": False, "target": "local", "comp": "gs"},
        {"name": "maple_seq_local_gs", "selector": "maple_v2_gram", "sequential": True, "target": "local", "comp": "gs"},
        {"name": "maple_seq_align_alpha", "selector": "maple_v2_gram", "sequential": True, "target": "align", "comp": "alpha"},
        {"name": "maple_seq_align_gs", "selector": "maple_v2_gram", "sequential": True, "target": "align", "comp": "gs"},
        {"name": "maple_seq_twin_gs", "selector": "maple_v2_gram", "sequential": True, "target": "align", "comp": "twin_gs"},
    ]

    report: Dict[str, Any] = {
        "model_id": args.model_id,
        "target_k": target_k,
        "num_cal": args.num_cal,
        "comp_cfg": {
            "matrix_ridge_frac": args.matrix_ridge,
            "damping": args.damping,
            "num_sweeps": 2,
            "alpha_ridge_frac": 0.02,
        },
        "baseline": baseline_metrics,
        "corpora": {},
    }

    selected_corpora = [c.strip() for c in args.corpora.split(",") if c.strip()]
    for corpus_name in selected_corpora:
        cal_seqs = corpora[corpus_name]
        restore_model_from_disk(
            model, teacher_layer_paths, num_experts, device, load_dtype, force_reload=(corpus_name != selected_corpora[0])
        )
        t_stream_start = time.time()
        teacher_stream = _compute_teacher_stream_cpu(model, cal_seqs, device, load_dtype)
        log_message(f"=== CORPUS {corpus_name} ({len(cal_seqs)} seqs, teacher stream {time.time() - t_stream_start:.1f}s) ===")
        report["corpora"][corpus_name] = {}
        sim_cache: Dict[str, Any] = {"stats": {}, "hope_f": {}}

        for mspec in methods:
            mname = mspec["name"]
            build_info = run_method_build(
                model=model,
                teacher_layer_paths=teacher_layer_paths,
                teacher_stream_cpu=teacher_stream,
                cal_seqs=cal_seqs,
                num_experts=num_experts,
                target_k=target_k,
                top_k=top_k,
                norm_topk=norm_topk,
                method_spec=mspec,
                comp_cfg=comp_cfg,
                device=device,
                dtype=load_dtype,
                sim_cache=sim_cache,
            )
            metrics, _ = evaluate_full_benchmark(model, tokenizer, eval_suite, teacher_dom_lp, device)
            entry = {
                "build_sec": build_info["build_sec"],
                "mean_layer_residual_reduction_pct": build_info["mean_layer_residual_reduction_pct"],
                **metrics,
            }
            report["corpora"][corpus_name][mname] = entry
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            log_message(
                f"  [{corpus_name:5s}] {mname:22s} | WT2={entry['wt2_ppl']:6.2f} | domPPL={entry['avg_dom_ppl']:6.2f} "
                f"| KLD={entry['avg_dom_kld']:.4f} | Top1={entry['avg_dom_top1']:5.2f}% | MCQ={entry['avg_mcq']:5.2f}% "
                f"| resDrop={entry['mean_layer_residual_reduction_pct']:5.1f}% | build={entry['build_sec']}s | eval={entry['eval_sec']}s"
            )
        del teacher_stream, sim_cache
        gc.collect()

    log_message(f"ZERO-TRAINING SUITE COMPLETE -> {report_path}")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
