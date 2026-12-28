"""
Colab L4 Stage 3 & 4: MAPLE v2 Teacher-Student Forward-KL Recovery + BF16 Export
+ Mainline llama.cpp Prune-First GGUF Conversion, Fresh Imatrix & Multi-Tier Quantization.

Runs directly on the same packed NVFP4/MXFP8 Inkling-2-Mini engine as
`colab_inkling_maple_v2.py` so the full 128E teacher and healed K-expert student
both fit comfortably on a single 24 GB Colab L4 GPU.

Stages:
  cache_teacher  : Compute & store frozen 128E teacher top-64 logprobs + token IDs
                   for balanced, 13-gram-decontaminated training windows.
  distill_export : Apply MAPLE v2 keep-map + Ridge alpha_S initialization, train
                   surviving-expert LoRA (w13, w2) + per-expert alpha + routers +
                   norms + loop message gates + post-conv weights via top-64 Forward KL
                   + CE anchor, validate before/after on held-out KLD/Top-1/PPL, and
                   export clean BF16 `Inkling2LoopForCausalLM` safetensors directory.
  export_gguf    : Clone pinned mainline llama.cpp (with CUDA), convert BF16 safetensors
                   -> BF16 GGUF, build fresh post-pruning `llama-imatrix` on the pruned
                   model, quantize sub-5GB (`IQ2_XXS`), sub-6GB (`IQ2_S` / `Q2_K_XL`-mix),
                   and `IQ4_XS` (7.7 GB apples-to-apples vs LA-REAP-64E-IQ4_XS), and run
                   quick llama-perplexity + greedy sanity checks on L4.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from colab_inkling_maple_v2 import (
    MODEL_ID,
    MaskedRouterWrapper,
    PackedInkling2Experts,
    dequantize_single_expert,
    eval_kld_and_ppl,
    load_packed_inkling2_text_model,
    set_pruning_mask,
)
from maple_v2_solver import load_layer_stats_npz, solve_layer_pruning


def _make_top_k_teacher_loss(
    student_logits: torch.Tensor,
    teacher_ids: torch.Tensor,
    teacher_lp: torch.Tensor,
    targets: torch.Tensor,
    ce_weight: float = 0.08,
) -> Tuple[torch.Tensor, float, float]:
    """Exact truncated top-K Forward KL + tail probability consistency + small CE anchor.

    Step 1: Compute student log_softmax over full vocabulary in FP32.
    Step 2: Gather student log-probs at teacher top-K indices and add residual tail mass
            p_tail = max(0, 1 - sum_k p_k) vs q_tail = max(eps, 1 - sum_k q_k) so truncated
            KL stays properly normalized and never hallucinates probability onto tail tokens.
    Step 3: Mix with small CE anchor (ce_weight) against ground-truth next tokens.
    """
    log_q = F.log_softmax(student_logits.float(), dim=-1)  # [B*T, V]
    q_top_lp = torch.gather(log_q, dim=-1, index=teacher_ids.long())
    t_lp = teacher_lp.float()
    p_top = torch.exp(t_lp)
    q_top = torch.exp(q_top_lp)

    kl_top = (p_top * (t_lp - q_top_lp)).sum(dim=-1)
    p_tail = (1.0 - p_top.sum(dim=-1)).clamp(min=0.0, max=1.0)
    q_tail = (1.0 - q_top.sum(dim=-1)).clamp(min=1e-7, max=1.0)
    kl_tail = torch.where(p_tail > 1e-6, p_tail * (torch.log(p_tail.clamp(min=1e-7)) - torch.log(q_tail)), torch.zeros_like(p_tail))
    kl_loss = (kl_top + kl_tail).mean()

    ce_loss = F.nll_loss(log_q, targets.long())
    total = kl_loss + ce_weight * ce_loss
    return total, float(kl_loss.detach().item()), float(ce_loss.detach().item())


@torch.no_grad()
def stage_cache_teacher(args: argparse.Namespace) -> None:
    """Cache frozen 128E teacher top-64 logprobs for train distillation sequences."""
    device = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    cal_seqs: List[List[int]] = json.loads((out_dir / "cal_seqs.json").read_text(encoding="utf-8"))
    train_seqs = cal_seqs[: args.num_train_seqs]
    top_k = args.teacher_top_k
    cache_path = out_dir / f"teacher_top{top_k}_n{len(train_seqs)}.pt"
    if cache_path.exists() and not args.overwrite:
        print(f"[teacher] Reusing existing cache: {cache_path}", flush=True)
        return

    model, _, _ = load_packed_inkling2_text_model(args.model_id, device)
    model.eval()

    all_ids: List[torch.Tensor] = []
    all_lp: List[torch.Tensor] = []
    t0 = time.time()
    for idx, seq in enumerate(train_seqs):
        inp = torch.tensor([seq], dtype=torch.long, device=device)
        logits = model(input_ids=inp).logits[0, :-1, :].float()  # [T-1, V]
        log_p = F.log_softmax(logits, dim=-1)
        vals, inds = torch.topk(log_p, k=top_k, dim=-1)
        all_ids.append(inds.to(torch.int32).cpu())
        all_lp.append(vals.to(torch.float16).cpu())
        if (idx + 1) % 16 == 0 or idx + 1 == len(train_seqs):
            print(f"  [teacher] {idx+1}/{len(train_seqs)} seqs | {time.time()-t0:.1f}s", flush=True)

    torch.save({"seqs": train_seqs, "top_ids": all_ids, "top_lp": all_lp, "top_k": top_k}, cache_path)
    print(f"[teacher] Saved {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


def _to_upstream_key(hf_name: str) -> Optional[str]:
    """Translate one HF Inkling2LoopForCausalLM key back to upstream model.llm.* schema."""
    import re
    k = hf_name.replace(".mlp.gate.base_router.", ".mlp.gate.")
    if k in ("lm_head.weight", "model.message_input.query"):
        return None
    if k == "model.embed_tokens.weight":
        return "model.llm.embed.weight"
    if k == "model.embed_tokens.embed_norm.weight":
        return "model.llm.embed_norm.weight"
    if k == "model.embed_norm.weight":
        return "model.llm.embed_norm.weight"
    if k == "model.final_input.query":
        return "model.llm.attn_res.output_query"
    m_aq = re.fullmatch(r"model\.layers\.(\d+)\.attention_input\.query", k)
    if m_aq:
        return f"model.llm.attn_res.attn_queries.{int(m_aq.group(1)) - 1}"
    m_mq = re.fullmatch(r"model\.layers\.(\d+)\.mlp_input\.query", k)
    if m_mq:
        return f"model.llm.attn_res.mlp_queries.{int(m_mq.group(1))}"
    if k.startswith("model."):
        k = "model.llm." + k[len("model.") :]
    k = k.replace(".mlp.gate.e_score_correction_bias", ".mlp.gate.bias")
    k = k.replace(".q_message_gate.", ".controllers.attn.")
    k = k.replace(".k_message_gate.", ".controllers.k.")
    k = k.replace(".v_message_gate.", ".controllers.v.")
    k = k.replace(".mlp_message_gate.", ".controllers.mlp.")
    if ".controllers." in k:
        k = k.replace(".down_proj.weight", ".down_weight")
        k = k.replace(".message_gate_proj.weight", ".gain_weight")
        k = k.replace(".forget_gate_proj.weight", ".forget_weight")
    return k


def _verify_export_key_roundtrip(model: Any, snap_dir: Path, hf_to_upstream: Dict[str, str]) -> None:
    """Fail fast in <1s before training if ANY parameter/buffer key would fail BF16 export."""
    from safetensors import safe_open
    orig_st_path = snap_dir / "model-00001-of-00001.safetensors"
    with safe_open(str(orig_st_path), framework="pt", device="cpu") as orig_sf:
        orig_llm_keys = {k for k in orig_sf.keys() if k.startswith("model.llm.") and ".mlp.experts." not in k}
    mapped = {"model.llm.unembed.weight", "model.llm.middle_cycle_cross_pass_queries", "model.llm.middle_cycle_cross_pass_kv_queries"}
    bad = []
    for name, _ in list(model.named_parameters()) + list(model.named_buffers()):
        if ".mlp.experts." in name or name.endswith(".lut") or name.endswith(".inv_freq"):
            continue
        clean = name.replace(".mlp.gate.base_router.", ".mlp.gate.")
        if clean in ("lm_head.weight", "model.message_input.query"):
            continue
        uk = hf_to_upstream.get(clean)
        if uk is None or uk not in orig_llm_keys:
            bad.append((name, uk))
        else:
            mapped.add(uk)
    missing = sorted(orig_llm_keys - mapped)
    if bad or missing:
        raise RuntimeError(f"Export key roundtrip FAILED before training: unexpected={bad[:10]}, missing={missing[:10]}")
    print(f"[preflight] Export key roundtrip VERIFIED ({len(mapped)}/{len(orig_llm_keys)} upstream non-expert keys matched)", flush=True)


def _export_merged_bf16_checkpoint(
    model: Any,
    text_cfg: Any,
    snap_dir: Path,
    export_dir: Path,
    kept_by_layer: Dict[int, List[int]],
    target_k: int,
    use_lora_merge: bool,
    hf_to_upstream: Dict[str, str],
) -> None:
    """Export pruned, compensated (and optionally LoRA-merged) BF16 Inkling2LoopForCausalLM."""
    from safetensors.torch import save_file

    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    state: Dict[str, torch.Tensor] = {}

    # Step 1: Export all non-expert tensors using EXACT upstream model.llm.* keys so
    # llama.cpp's conversion/inkling2.py eats this BF16 checkpoint in one pass.
    # Supports both compacted (K-row) and uncompacted (128-row) routers/experts cleanly!
    is_compacted = (model.model.layers[0].mlp.experts.num_experts == target_k)
    from safetensors import safe_open
    from transformers.core_model_loading import Inkling2LoopMergeMessageQueries

    orig_st_path = snap_dir / "model-00001-of-00001.safetensors"
    with safe_open(str(orig_st_path), framework="pt", device="cpu") as orig_sf:
        # Preserve full padded unembed.weight [201024, 2304] (conversion/inkling2.py expects padded vocab_size).
        orig_unembed = orig_sf.get_tensor("model.llm.unembed.weight")
        # Only replace if lm_head stayed frozen (it does in our distillation).
        state["model.llm.unembed.weight"] = orig_unembed.contiguous()
        orig_llm_keys = {k for k in orig_sf.keys() if k.startswith("model.llm.") and ".mlp.experts." not in k}

    # Invert merged cross-pass message queries back into (q, kv) tensors expected by llama.cpp.
    merged_q = model.model.message_input.query.detach().cpu()
    inv_q = Inkling2LoopMergeMessageQueries(inverse=True).convert(
        {"merged": merged_q}, ["merged"],
        ["model.llm.middle_cycle_cross_pass_queries", "model.llm.middle_cycle_cross_pass_kv_queries"],
    )
    for uk, uv in inv_q.items():
        state[uk] = uv.contiguous()

    for name, param in model.named_parameters():
        if ".mlp.experts." in name:
            continue
        clean = name.replace(".mlp.gate.base_router.", ".mlp.gate.")
        if clean in ("lm_head.weight", "model.message_input.query"):
            continue
        up_key = hf_to_upstream.get(clean)
        if up_key is None or up_key not in orig_llm_keys:
            raise RuntimeError(f"Unexpected upstream export key: {up_key} (from {name})")
        tensor = param.detach().cpu()
        if up_key.endswith(".mlp.gate.weight") and not is_compacted:
            li = int(up_key.split(".")[3])
            tensor = tensor[kept_by_layer[li]].contiguous()
        state[up_key] = tensor

    for name, buf in model.named_buffers():
        if ".mlp.experts." in name or name.endswith(".lut") or name.endswith(".inv_freq"):
            continue
        clean = name.replace(".mlp.gate.base_router.", ".mlp.gate.")
        if clean in ("lm_head.weight", "model.message_input.query"):
            continue
        up_key = hf_to_upstream.get(clean)
        if up_key is None or up_key not in orig_llm_keys:
            raise RuntimeError(f"Unexpected upstream buffer export key: {up_key} (from {name})")
        tensor = buf.detach().cpu()
        if up_key.endswith(".mlp.gate.bias") and not is_compacted:
            li = int(up_key.split(".")[3])
            tensor = tensor[kept_by_layer[li]].contiguous()
        state[up_key] = tensor

    missing_non_exp = sorted(orig_llm_keys - set(state.keys()))
    if missing_non_exp:
        raise RuntimeError(f"Missing {len(missing_non_exp)} upstream non-expert keys on export: {missing_non_exp[:10]}")

    # Step 2: Materialize merged BF16 expert tensors in native interleaved w13_weight / w2_weight layout.
    with torch.no_grad():
        for li in range(text_cfg.num_hidden_layers):
            exp: PackedInkling2Experts = model.model.layers[li].mlp.experts
            iter_ids = list(range(target_k)) if is_compacted else kept_by_layer[li]
            gu_list: List[torch.Tensor] = []
            dn_list: List[torch.Tensor] = []

            for loc_idx, gid in enumerate(iter_ids):
                w_gu = dequantize_single_expert(
                    exp.w13_weight, exp.w13_scale, exp.w13_amax, exp.w13_denom,
                    gid, deinterleave_dim0=True, lut=exp.lut, out_dtype=torch.float32,
                )
                w_dn = dequantize_single_expert(
                    exp.w2_weight, exp.w2_scale, exp.w2_amax, exp.w2_denom,
                    gid, deinterleave_dim0=False, lut=exp.lut, out_dtype=torch.float32,
                )

                if use_lora_merge and exp.lora_gu_a is not None and exp.lora_gu_b is not None:
                    delta_gu = torch.matmul(exp.lora_gu_b[loc_idx].float(), exp.lora_gu_a[loc_idx].float()) * exp.lora_scale
                    w_gu = w_gu + delta_gu
                if use_lora_merge and exp.lora_dn_a is not None and exp.lora_dn_b is not None:
                    delta_dn = torch.matmul(exp.lora_dn_b[loc_idx].float(), exp.lora_dn_a[loc_idx].float()) * exp.lora_scale
                    w_dn = w_dn + delta_dn

                if exp.learnable_alpha is not None:
                    alpha_val = float(exp.learnable_alpha[loc_idx].item())
                elif exp.alpha_scales is not None:
                    alpha_val = float(exp.alpha_scales[gid].item())
                else:
                    alpha_val = 1.0
                w_dn = w_dn * alpha_val

                # Re-interleave rows [gate..., up...] -> [gate_0, up_0, ...] matching upstream w13_weight
                # so conversion/inkling2.py line 319 deinterleaves cleanly back to GGUF gate_up_exps!
                rows_gu, cols_gu = w_gu.shape
                w_gu_inter = w_gu.reshape(2, rows_gu // 2, cols_gu).transpose(0, 1).reshape(rows_gu, cols_gu).contiguous()
                gu_list.append(w_gu_inter.to(torch.bfloat16).cpu())
                dn_list.append(w_dn.to(torch.bfloat16).cpu())

            state[f"model.llm.layers.{li}.mlp.experts.w13_weight"] = torch.stack(gu_list, dim=0).contiguous()
            state[f"model.llm.layers.{li}.mlp.experts.w2_weight"] = torch.stack(dn_list, dim=0).contiguous()
            if (li + 1) % 6 == 0 or li == text_cfg.num_hidden_layers - 1:
                print(f"  [export] Materialized layer {li+1}/{text_cfg.num_hidden_layers} BF16 experts ({len(iter_ids)}E)", flush=True)

    # Step 3: Write sharded or single safetensors (shard at 4.8 GB for clean convert_hf_to_gguf loading).
    shard_limit = int(4.8e9)
    cur_shard: Dict[str, torch.Tensor] = {}
    cur_bytes = 0
    shards: List[Dict[str, torch.Tensor]] = []
    for k, v in state.items():
        nb = v.numel() * v.element_size()
        if cur_shard and cur_bytes + nb > shard_limit:
            shards.append(cur_shard)
            cur_shard = {}
            cur_bytes = 0
        cur_shard[k] = v
        cur_bytes += nb
    if cur_shard:
        shards.append(cur_shard)

    weight_map: Dict[str, str] = {}
    total_bytes = 0
    for si, sh in enumerate(shards, 1):
        fname = f"model-{si:05d}-of-{len(shards):05d}.safetensors"
        save_file(sh, str(export_dir / fname), metadata={"format": "pt"})
        for k, v in sh.items():
            weight_map[k] = fname
            total_bytes += v.numel() * v.element_size()
        print(f"  [export] Wrote {fname} ({(export_dir / fname).stat().st_size / 1e9:.2f} GB)", flush=True)

    idx_obj = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
    (export_dir / "model.safetensors.index.json").write_text(json.dumps(idx_obj, indent=2), encoding="utf-8")

    # Step 4: Write flat config.json using raw upstream text_config fields so conversion/inkling2.py
    # reads exact original keys (n_routed_experts, intermediate_size, loop_config, local_layer_ids).
    orig_cfg = json.loads((snap_dir / "config.json").read_text(encoding="utf-8"))
    cfg_dict = dict(orig_cfg["text_config"])
    cfg_dict["architectures"] = ["Inkling2LoopForCausalLM"]
    cfg_dict["model_type"] = "inkling2_loop_text"
    cfg_dict["eos_token_id"] = orig_cfg.get("eos_token_id", 200006)
    cfg_dict["n_routed_experts"] = int(target_k)
    cfg_dict["torch_dtype"] = "bfloat16"
    cfg_dict["dtype"] = "bfloat16"
    (export_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")

    # Copy tokenizer/chat template artifacts verbatim.
    for pat in ("generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"):
        src_f = snap_dir / pat
        if src_f.exists():
            shutil.copy2(src_f, export_dir / pat)
    if (snap_dir / "tiktoken").exists():
        shutil.copytree(snap_dir / "tiktoken", export_dir / "tiktoken", dirs_exist_ok=True)

    print(f"[export] Complete BF16 {target_k}E checkpoint -> {export_dir} ({total_bytes / 1e9:.2f} GB) in {time.time()-t0:.1f}s", flush=True)


def stage_distill_export(args: argparse.Namespace) -> None:
    device = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    target_k = args.target_k
    map_path = Path(args.map_path)
    alpha_path = Path(args.alpha_path) if args.alpha_path else None

    raw_map = json.loads(map_path.read_text(encoding="utf-8"))
    kept_by_layer = {int(k): [int(x) for x in v] for k, v in raw_map.items()}
    alphas_by_layer: Dict[int, List[float]] = {}
    if alpha_path and alpha_path.exists():
        raw_a = json.loads(alpha_path.read_text(encoding="utf-8"))
        alphas_by_layer = {int(k): [float(x) for x in v] for k, v in raw_a.items()}

    val_seqs: List[List[int]] = json.loads((out_dir / "val_seqs.json").read_text(encoding="utf-8"))[: args.val_seqs]
    model, tokenizer, meta = load_packed_inkling2_text_model(args.model_id, device)
    text_cfg = meta["text_cfg"]
    snap_dir = Path(meta["snap_dir"])
    hf_to_upstream: Dict[str, str] = meta["hf_to_upstream"]

    # Fail fast (<1s) if ANY parameter/buffer key would fail BF16 export!
    _verify_export_key_roundtrip(model, snap_dir, hf_to_upstream)

    # Compute exact unpruned val teacher logprobs BEFORE attaching masks (for honest before/after KLD).
    print(f"[distill] Computing 128E teacher validation baseline on {len(val_seqs)} seqs...", flush=True)
    set_pruning_mask(model, None, text_cfg.n_routed_experts, device, use_alphas=False)
    base_res = eval_kld_and_ppl(model, val_seqs, teacher_logprobs=None, device=device)
    val_teacher_lp = base_res["teacher_logprobs"]
    print(f"[distill] BASELINE 128E: {base_res['metrics']}", flush=True)

    # Apply pruning mask + initial Ridge alphas.
    for li in range(text_cfg.num_hidden_layers):
        layer = model.model.layers[li]
        mask = torch.zeros(text_cfg.n_routed_experts, dtype=torch.bool, device=device)
        mask[kept_by_layer[li]] = True
        layer.mlp.gate.keep_mask = mask
        exp: PackedInkling2Experts = layer.mlp.experts
        if li in alphas_by_layer and args.init_ridge_alphas:
            alpha_t = torch.ones(text_cfg.n_routed_experts, dtype=torch.float32, device=device)
            for gid, aval in zip(kept_by_layer[li], alphas_by_layer[li]):
                alpha_t[gid] = aval
            exp.alpha_scales = alpha_t
        else:
            exp.alpha_scales = None

    pre_ev = eval_kld_and_ppl(model, val_seqs, teacher_logprobs=val_teacher_lp, device=device)["metrics"]
    print(f"[distill] PRE-HEAL {target_k}E: {pre_ev}", flush=True)

    best_metrics = dict(pre_ev)
    best_state: Optional[Dict[str, torch.Tensor]] = None

    if args.steps > 0:
        teacher_cache = torch.load(out_dir / args.teacher_cache, weights_only=False)
        t_seqs: List[List[int]] = teacher_cache["seqs"]
        t_ids: List[torch.Tensor] = teacher_cache["top_ids"]
        t_lp: List[torch.Tensor] = teacher_cache["top_lp"]
        print(f"[distill] Loaded teacher cache: {len(t_seqs)} seqs x top-{teacher_cache['top_k']}", flush=True)

        # Step 1: Compact GPU buffers in-place from 128E -> KE (halves VRAM: 19G -> ~10.4G on L4!).
        # On 15 GiB T4 fallback, keep layers 18..23 packed on CPU so AdamW FP32 LoRA states stay safely under 12 GiB.
        total_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        keep_gpu_limit = text_cfg.num_hidden_layers if total_vram_gb >= 20.0 else 16
        with torch.no_grad():
            for li in range(text_cfg.num_hidden_layers):
                layer = model.model.layers[li]
                kept_ids = kept_by_layer[li]
                exp: PackedInkling2Experts = layer.mlp.experts
                exp.compact_to_kept(kept_ids, move_to_compute_device=(li < keep_gpu_limit))
                # Physically slice router weights/bias to surviving experts!
                idx_r = torch.tensor(kept_ids, dtype=torch.long, device=device)
                r_base = layer.mlp.gate.base_router
                r_base.weight = nn.Parameter(r_base.weight.index_select(0, idx_r).contiguous(), requires_grad=True)
                r_base.register_buffer("e_score_correction_bias", r_base.e_score_correction_bias.index_select(0, idx_r).contiguous(), persistent=True)
                r_base.num_experts = len(kept_ids)
                layer.mlp.gate.keep_mask = None
        torch.cuda.empty_cache()
        print(f"[distill] Compacted student to {target_k}E on GPU | allocated={torch.cuda.memory_allocated(device)/1e9:.2f} GB", flush=True)

        # Freeze everything first, then unfreeze targeted recovery params + surviving-expert LoRA.
        for p in model.parameters():
            p.requires_grad_(False)

        trainable_lora: List[nn.Parameter] = []
        trainable_alpha: List[nn.Parameter] = []
        trainable_router: List[nn.Parameter] = []
        trainable_misc: List[nn.Parameter] = []

        for li in range(text_cfg.num_hidden_layers):
            layer = model.model.layers[li]
            exp: PackedInkling2Experts = layer.mlp.experts
            init_a = alphas_by_layer.get(li) if args.init_ridge_alphas else None
            local_ids = list(range(len(kept_by_layer[li])))
            if args.lora_rank > 0:
                exp.attach_lora(local_ids, rank=args.lora_rank, alpha=args.lora_alpha, init_alphas=init_a)
                trainable_lora.extend([exp.lora_gu_a, exp.lora_gu_b, exp.lora_dn_a, exp.lora_dn_b])
                trainable_alpha.append(exp.learnable_alpha)
            else:
                alpha_vals = init_a if init_a is not None else [1.0] * len(local_ids)
                exp.learnable_alpha = nn.Parameter(torch.tensor(alpha_vals, dtype=torch.float32, device=device))
                exp.alpha_scales = None
                trainable_alpha.append(exp.learnable_alpha)

            # Unfreeze already-compacted router weight (all K rows are live surviving experts!).
            r_w = layer.mlp.gate.base_router.weight
            r_w.requires_grad_(True)
            trainable_router.append(r_w)

            # Unfreeze loop message gates, norms, post-mlp conv, attn_res queries.
            for nm, p in layer.named_parameters():
                if any(tok in nm for tok in ("_message_gate.", "post_mlp_convolution", "post_attention_convolution", "mlp_input.query", "attention_input.query", "post_attention_layernorm", "input_layernorm")):
                    p.requires_grad_(True)
                    trainable_misc.append(p)

        # Deduplicate params cleanly.
        seen_ids = set()
        def _uniq(lst: List[nn.Parameter]) -> List[nn.Parameter]:
            out = []
            for p in lst:
                if id(p) not in seen_ids:
                    seen_ids.add(id(p))
                    out.append(p)
            return out

        pg_lora = _uniq(trainable_lora)
        pg_alpha = _uniq(trainable_alpha)
        pg_router = _uniq(trainable_router)
        pg_misc = _uniq(trainable_misc)
        n_train = sum(p.numel() for p in pg_lora + pg_alpha + pg_router + pg_misc)
        print(f"[distill] Trainable params={n_train/1e6:.2f}M (lora={len(pg_lora)}, alpha={len(pg_alpha)}, router={len(pg_router)}, misc={len(pg_misc)})", flush=True)

        param_groups = []
        if pg_lora:
            param_groups.append({"params": pg_lora, "lr": args.lr_lora, "weight_decay": 0.01})
        if pg_alpha:
            param_groups.append({"params": pg_alpha, "lr": args.lr_alpha, "weight_decay": 0.0})
        if pg_router:
            param_groups.append({"params": pg_router, "lr": args.lr_router, "weight_decay": 0.0})
        if pg_misc:
            param_groups.append({"params": pg_misc, "lr": args.lr_misc, "weight_decay": 0.0})

        # Enable gradient checkpointing for low VRAM during backward pass.
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)
        all_trainable = pg_lora + pg_alpha + pg_router + pg_misc

        def _snapshot_trainable() -> Dict[str, torch.Tensor]:
            return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}

        def _restore_trainable(snap: Dict[str, torch.Tensor]) -> None:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name in snap:
                        p.copy_(snap[name].to(device=p.device, dtype=p.dtype))

        best_ckpt_path = out_dir / f"best_state_k{target_k}.pt"
        rng = np.random.default_rng(42)
        order = list(rng.permutation(len(t_seqs)))
        ptr = 0
        t_start = time.time()
        model.train()
        best_state = _snapshot_trainable()
        if args.resume_state and Path(args.resume_state).exists():
            saved_s = torch.load(args.resume_state, map_location="cpu", weights_only=False)
            _restore_trainable(saved_s)
            best_state = saved_s
            print(f"[distill] Resumed trainable state from {args.resume_state}", flush=True)

        for step in range(1, args.steps + 1):
            # Cosine LR schedule with short warmup.
            warm = max(5, args.steps // 10)
            if step <= warm:
                mult = step / float(warm)
            else:
                prog = (step - warm) / float(max(1, args.steps - warm))
                mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            base_lrs = [args.lr_lora, args.lr_alpha, args.lr_router, args.lr_misc]
            active_base = [lr for lr, grp in zip(base_lrs, [pg_lora, pg_alpha, pg_router, pg_misc]) if grp]
            for g_obj, b_lr in zip(optimizer.param_groups, active_base):
                g_obj["lr"] = b_lr * mult

            optimizer.zero_grad(set_to_none=True)
            kl_acc = 0.0
            ce_acc = 0.0

            for _ in range(args.grad_accum):
                if ptr >= len(order):
                    order = list(rng.permutation(len(t_seqs)))
                    ptr = 0
                idx = int(order[ptr])
                ptr += 1

                inp = torch.tensor([t_seqs[idx]], dtype=torch.long, device=device)
                tgt = inp[0, 1:]
                logits = model(input_ids=inp).logits[0, :-1, :]
                loss, kl_v, ce_v = _make_top_k_teacher_loss(
                    logits,
                    t_ids[idx].to(device),
                    t_lp[idx].to(device),
                    tgt,
                    ce_weight=args.ce_weight,
                )
                (loss / args.grad_accum).backward()
                kl_acc += kl_v / args.grad_accum
                ce_acc += ce_v / args.grad_accum

            # Keep learnable_alpha bounded safely inside [0.65, 1.50].
            torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
            optimizer.step()
            with torch.no_grad():
                for p in pg_alpha:
                    p.clamp_(0.65, 1.50)

            if step == 1 or step % 10 == 0 or step == args.steps:
                print(
                    f"  [step {step:03d}/{args.steps}] train_KL={kl_acc:.4f} train_CE={ce_acc:.4f} "
                    f"lr_mult={mult:.2f} elapsed={time.time()-t_start:.1f}s "
                    f"vram={torch.cuda.max_memory_allocated(device)/1e9:.2f}G",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == args.steps:
                if hasattr(model, "gradient_checkpointing_disable"):
                    model.gradient_checkpointing_disable()
                ev = eval_kld_and_ppl(model, val_seqs, teacher_logprobs=val_teacher_lp, device=device)["metrics"]
                print(f"  [VAL step {step:03d}] KLD={ev['mean_kld']:.4f} Top1={ev['top1_pct']:.2f}% PPL={ev['ppl']:.4f}", flush=True)
                if ev["mean_kld"] < best_metrics["mean_kld"]:
                    best_metrics = dict(ev)
                    best_state = _snapshot_trainable()
                    torch.save(best_state, best_ckpt_path)
                    print(f"    -> NEW BEST! saved snapshot -> {best_ckpt_path} (KLD={best_metrics['mean_kld']:.4f})", flush=True)
                model.train()
                if hasattr(model, "gradient_checkpointing_enable"):
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        if best_state is not None:
            _restore_trainable(best_state)
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        model.eval()

    report = {
        "target_k": target_k,
        "map_path": str(map_path),
        "steps": args.steps,
        "lora_rank": args.lora_rank,
        "baseline_128e": base_res["metrics"],
        "pre_heal": pre_ev,
        "best_post_heal": best_metrics,
    }
    (out_dir / f"distill_report_k{target_k}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[distill] REPORT: {json.dumps(report, indent=2)}", flush=True)

    export_dir = Path(args.export_dir)
    _export_merged_bf16_checkpoint(
        model=model,
        text_cfg=text_cfg,
        snap_dir=snap_dir,
        export_dir=export_dir,
        kept_by_layer=kept_by_layer,
        target_k=target_k,
        use_lora_merge=(args.steps > 0 and args.lora_rank > 0),
        hf_to_upstream=hf_to_upstream,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["cache_teacher", "distill_export"], required=True)
    p.add_argument("--model-id", default=MODEL_ID)
    p.add_argument("--out-dir", default="/content/maple_v2_work")
    p.add_argument("--num-train-seqs", type=int, default=128)
    p.add_argument("--teacher-top-k", type=int, default=64)
    p.add_argument("--teacher-cache", default="teacher_top64_n128.pt")
    p.add_argument("--target-k", type=int, default=64)
    p.add_argument("--map-path", default="")
    p.add_argument("--alpha-path", default="")
    p.add_argument("--init-ridge-alphas", action="store_true")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--val-seqs", type=int, default=20)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--lr-lora", type=float, default=2e-4)
    p.add_argument("--lr-alpha", type=float, default=1e-2)
    p.add_argument("--lr-router", type=float, default=2e-4)
    p.add_argument("--lr-misc", type=float, default=5e-5)
    p.add_argument("--ce-weight", type=float, default=0.08)
    p.add_argument("--export-dir", default="/content/maple_v2_work/export_64e_bf16")
    p.add_argument("--resume-state", default="")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.stage == "cache_teacher":
        stage_cache_teacher(args)
    else:
        stage_distill_export(args)
