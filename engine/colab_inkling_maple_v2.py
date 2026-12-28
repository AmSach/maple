"""
Colab L4 Driver: Inkling-2-Mini MAPLE v2 Exact Packed Profiling, Head-to-Head
REAP vs LA-REAP vs MAPLE v2 Ablation, Teacher-Student Forward-KL Recovery
(with Surviving-Expert LoRA + Router/Scale/Controller Tuning), and BF16 Export.

Architecture notes (verified against transformers 5.24.1 & thinkingmachines/Inkling-2-Mini):
  - Inkling-2-Mini has 24 physical layers; layers 6..17 loop 3 times (48 logical layers).
  - Layers 0..19 store routed experts in NVFP4 (U8 nibbles + F8_E4M3 block-16 scales + F32 amax/denom).
  - Layers 20..23 store routed experts in MXFP8 (F8_E4M3 weights + U8 ue8m0 block-32 scales).
  - Keeping all 128 experts packed on GPU consumes ~18.0 GB total VRAM (fits 100% on L4 24 GB!).
  - Only the active expert slice is dequantized to BF16 during forward passes.

Stages:
  probe          : Load packed 128E text model, assert zero missing keys, verify NVFP4/MXFP8
                   dequant parity vs transformers.Inkling2LoopDequantizeExperts, run greedy check.
  profile        : Stream 13-gram-decontaminated multi-domain corpus (code, math, reasoning,
                   tool, prose), record exact FP64 [P, E, E] gated output Gram matrices +
                   REAP/LA-REAP/Freq stats per layer and pass, save `inkling_stats.npz`.
  ablate         : Apples-to-apples full-vocab held-out Forward KLD, Top-1 Agreement, and PPL
                   across unpruned_128E, freq, reap_mean, reap_mass, la_reap_mean, la_reap_mass,
                   la_reap_hybrid, maple_v2_gram, and maple_v2_ridge at --k-values (e.g. 64,80,96).
  cache_teacher  : Save frozen 128E teacher top-64 logprobs for distillation sequences on disk.
  distill_export : Prune to --target-k using winning MAPLE v2 map + Ridge alpha_S, attach
                   trainable rank-R LoRA on surviving experts + unfreeze routers/scales/norms/
                   controllers, minimize Forward KL + small CE anchor vs cached teacher, evaluate
                   held-out KLD/Top-1/PPL before & after healing, merge W_bf16, and save clean
                   BF16 Inkling2LoopForCausalLM safetensors ready for convert_hf_to_gguf.py.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from maple_v2_solver import (
    LayerProfileStats,
    load_layer_stats_npz,
    save_layer_stats_npz,
    solve_layer_pruning,
)

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def build_byte_to_e2m1_lut(device: torch.device, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Build [256, 2] LUT decoding one NVFP4 byte -> (even, odd) values.

    BF16 represents every E2M1 value {0, 0.5, 1, 1.5, 2, 3, 4, 6} exactly while
    halving intermediate HBM memory bandwidth during forward/backward passes.
    """
    e2m1 = torch.tensor(E2M1_VALUES, dtype=dtype, device=device)
    byte_vals = torch.arange(256, device=device)
    return torch.stack((e2m1[byte_vals & 0xF], e2m1[byte_vals >> 4]), dim=-1)


def dequantize_single_expert(
    weight: torch.Tensor,
    scale: torch.Tensor,
    amax: Optional[torch.Tensor],
    denominator: Optional[torch.Tensor],
    expert_idx: int,
    deinterleave_dim0: bool,
    lut: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize ONE expert matrix matching transformers.Inkling2LoopDequantizeExperts exactly.

    Step 1: Slice expert_idx from packed NVFP4 (U8 + F8_E4M3 block-16) or MXFP8 (F8_E4M3 + U8 block-32),
            staging cleanly to lut.device when the packed layer resides in host RAM (e.g. 15 GB T4 fallback).
    Step 2: Multiply by block scale in BF16 (exact for E2M1*E4M3 dynamic range) when out_dtype==BF16,
            or FP32 when exporting/merging in high precision.
    Step 3: For fused gate_up (w13), deinterleave rows [gate_0, up_0, ...] -> [gate..., up...].
    """
    compute_device = lut.device
    rows = weight.shape[1]
    use_fast_bf16 = (out_dtype == torch.bfloat16 and lut.dtype == torch.bfloat16)
    work_dtype = torch.bfloat16 if use_fast_bf16 else torch.float32
    work_lut = lut if lut.dtype == work_dtype else lut.to(work_dtype)
    block_scale = scale[expert_idx].to(device=compute_device, dtype=work_dtype, non_blocking=True)
    if amax is None:
        # MXFP8: [rows, cols], block_size=32, scale=2**(u8 - 127)
        cols = weight.shape[2]
        w_slice = weight[expert_idx].to(device=compute_device, non_blocking=True)
        vals = w_slice.to(work_dtype).view(rows, -1, 32)
        s_raw = scale[expert_idx].to(device=compute_device, dtype=torch.float32, non_blocking=True)
        scale_f = torch.exp2(s_raw - 127.0).to(work_dtype)
        mat = (vals * scale_f[..., None]).reshape(rows, cols)
    else:
        # NVFP4: [rows, cols//2] U8 -> [rows, cols], block_size=16, scale=F8_E4M3
        cols = weight.shape[2] * 2
        w_slice = weight[expert_idx].to(device=compute_device, non_blocking=True)
        codes = (w_slice if w_slice.dtype == torch.uint8 else w_slice.to(torch.uint8)).long()
        amax_val = amax[expert_idx].to(device=compute_device, dtype=torch.float32, non_blocking=True)
        denom_val = denominator.to(device=compute_device, dtype=torch.float32).squeeze()
        expert_factor = (amax_val / denom_val).to(work_dtype)
        vals = work_lut[codes].view(rows, -1, 16) * (block_scale * expert_factor)[..., None]
        mat = vals.reshape(rows, cols)

    if deinterleave_dim0:
        # Matches transformers Interleave(dim=1, inverse=False) on [E, 2*d_ff, d] -> dim=0 per expert.
        mat = mat.reshape(rows // 2, 2, cols).transpose(0, 1).reshape(rows, cols).contiguous()
    return mat if mat.dtype == out_dtype else mat.to(out_dtype)


class PackedInkling2Experts(nn.Module):
    """Drop-in replacement for Inkling2LoopExperts holding NVFP4/MXFP8 packed on GPU.

    Supports:
      - Exact single-expert dequant-on-the-fly forward (fits full 128E inside 24 GB VRAM).
      - Fast FP64 Gram + REAP/Freq activation profiling via attached `stats_collector`.
      - Zero-reload pruning mask (`keep_mask` [E] bool) and per-expert multiplier (`alpha_scales` [E]).
      - Optional surviving-expert LoRA adapters (`lora_gu_a/b`, `lora_dn_a/b`) for KL recovery training.
    """

    def __init__(
        self,
        layer_idx: int,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        act_fn: nn.Module,
        w13_weight: torch.Tensor,
        w13_scale: torch.Tensor,
        w13_amax: Optional[torch.Tensor],
        w13_denom: Optional[torch.Tensor],
        w2_weight: torch.Tensor,
        w2_scale: torch.Tensor,
        w2_amax: Optional[torch.Tensor],
        w2_denom: Optional[torch.Tensor],
        lut: torch.Tensor,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = act_fn

        self.register_buffer("w13_weight", w13_weight, persistent=False)
        self.register_buffer("w13_scale", w13_scale, persistent=False)
        self.register_buffer("w13_amax", w13_amax, persistent=False)
        self.register_buffer("w13_denom", w13_denom, persistent=False)
        self.register_buffer("w2_weight", w2_weight, persistent=False)
        self.register_buffer("w2_scale", w2_scale, persistent=False)
        self.register_buffer("w2_amax", w2_amax, persistent=False)
        self.register_buffer("w2_denom", w2_denom, persistent=False)
        self.register_buffer("lut", lut, persistent=False)

        self.alpha_scales: Optional[torch.Tensor] = None  # [E] float32 multiplier (folded into w2 on export)
        self.learnable_alpha: Optional[nn.Parameter] = None  # [K] during distillation
        self.kept_global_ids: Optional[List[int]] = None
        self.global_to_local: Optional[Dict[int, int]] = None

        # Optional profiling hook state (set externally during --stage profile).
        self.profiler: Optional["MoEStatsCollector"] = None

        # Optional surviving-expert LoRA adapters (attached only during --stage distill_export).
        self.lora_rank: int = 0
        self.lora_scale: float = 1.0
        self.lora_gu_a: Optional[nn.Parameter] = None  # [K, r, d]
        self.lora_gu_b: Optional[nn.Parameter] = None  # [K, 2*d_ff, r]
        self.lora_dn_a: Optional[nn.Parameter] = None  # [K, r, d_ff]
        self.lora_dn_b: Optional[nn.Parameter] = None  # [K, d, r]

    def attach_lora(self, kept_ids: List[int], rank: int = 32, alpha: float = 32.0, init_alphas: Optional[List[float]] = None) -> None:
        device = self.lut.device
        self.kept_global_ids = list(kept_ids)
        self.global_to_local = {gid: loc for loc, gid in enumerate(kept_ids)}
        num_kept = len(kept_ids)
        self.lora_rank = rank
        self.lora_scale = alpha / float(rank)

        # Keep LoRA weights in FP32 to prevent BF16 AdamW update underflow.
        gu_a = torch.empty(num_kept, rank, self.hidden_dim, dtype=torch.float32, device=device)
        gu_b = torch.zeros(num_kept, 2 * self.intermediate_dim, rank, dtype=torch.float32, device=device)
        dn_a = torch.empty(num_kept, rank, self.intermediate_dim, dtype=torch.float32, device=device)
        dn_b = torch.zeros(num_kept, self.hidden_dim, rank, dtype=torch.float32, device=device)
        nn.init.kaiming_uniform_(gu_a, a=math.sqrt(5))
        nn.init.kaiming_uniform_(dn_a, a=math.sqrt(5))

        self.lora_gu_a = nn.Parameter(gu_a)
        self.lora_gu_b = nn.Parameter(gu_b)
        self.lora_dn_a = nn.Parameter(dn_a)
        self.lora_dn_b = nn.Parameter(dn_b)

        if init_alphas is None:
            alpha_t = torch.ones(num_kept, dtype=torch.float32, device=device)
        else:
            alpha_t = torch.tensor(init_alphas, dtype=torch.float32, device=device)
        self.learnable_alpha = nn.Parameter(alpha_t)
        self.alpha_scales = None

    def compact_to_kept(self, kept_ids: List[int], move_to_compute_device: bool = False) -> None:
        """Slice packed NVFP4/MXFP8 buffers in-place to only surviving experts to halve VRAM.

        Remaps global expert IDs -> local indices [0..K-1] transparently while updating
        `self.num_experts = K` so router indices sliced to kept_ids match 1:1.
        """
        idx_t = torch.tensor(kept_ids, dtype=torch.long, device=self.w13_weight.device)
        target_dev = self.lut.device if move_to_compute_device else self.w13_weight.device
        self.w13_weight = self.w13_weight.index_select(0, idx_t).to(device=target_dev).contiguous()
        self.w13_scale = self.w13_scale.index_select(0, idx_t).to(device=target_dev).contiguous()
        if self.w13_amax is not None:
            self.w13_amax = self.w13_amax.index_select(0, idx_t).to(device=target_dev).contiguous()
        if self.w13_denom is not None:
            self.w13_denom = self.w13_denom.to(device=target_dev).contiguous()
        self.w2_weight = self.w2_weight.index_select(0, idx_t).to(device=target_dev).contiguous()
        self.w2_scale = self.w2_scale.index_select(0, idx_t).to(device=target_dev).contiguous()
        if self.w2_amax is not None:
            self.w2_amax = self.w2_amax.index_select(0, idx_t).to(device=target_dev).contiguous()
        if self.w2_denom is not None:
            self.w2_denom = self.w2_denom.to(device=target_dev).contiguous()
        self.num_experts = len(kept_ids)
        self.kept_global_ids = list(range(len(kept_ids)))
        self.global_to_local = {i: i for i in range(len(kept_ids))}
        self.alpha_scales = None

    def _get_expert_mats(self, expert_idx: int, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        w_gu = dequantize_single_expert(
            self.w13_weight, self.w13_scale, self.w13_amax, self.w13_denom,
            expert_idx, deinterleave_dim0=True, lut=self.lut, out_dtype=dtype,
        )
        w_dn = dequantize_single_expert(
            self.w2_weight, self.w2_scale, self.w2_amax, self.w2_denom,
            expert_idx, deinterleave_dim0=False, lut=self.lut, out_dtype=dtype,
        )
        return w_gu, w_dn

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        top_k = top_k_index.shape[1]
        out_dtype = hidden_states.dtype
        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)

        # Capture per-token unweighted & gated expert outputs only when profiling.
        collect = self.profiler is not None and self.profiler.active
        gated_buf = None
        unweighted_norms = None
        if collect:
            gated_buf = torch.zeros(num_tokens, top_k, self.hidden_dim, dtype=torch.float32, device=hidden_states.device)
            unweighted_norms = torch.zeros(num_tokens, top_k, dtype=torch.float32, device=hidden_states.device)

        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit_ids = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero(as_tuple=False).squeeze(-1).tolist()

        for expert_idx in expert_hit_ids:
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            cur_in = hidden_states[token_idx]
            w_gu, w_dn = self._get_expert_mats(expert_idx, out_dtype)

            gu_out = F.linear(cur_in, w_gu)
            loc_idx = self.global_to_local.get(expert_idx) if self.global_to_local is not None else None
            if loc_idx is not None and self.lora_gu_a is not None and self.lora_gu_b is not None:
                lora_h = F.linear(cur_in.to(self.lora_gu_a.dtype), self.lora_gu_a[loc_idx])
                gu_out = gu_out + (F.linear(lora_h, self.lora_gu_b[loc_idx]) * self.lora_scale).to(gu_out.dtype)

            gate, up = gu_out.chunk(2, dim=-1)
            mid = self.act_fn(gate, up)
            raw_out = F.linear(mid, w_dn)
            if loc_idx is not None and self.lora_dn_a is not None and self.lora_dn_b is not None:
                lora_m = F.linear(mid.to(self.lora_dn_a.dtype), self.lora_dn_a[loc_idx])
                raw_out = raw_out + (F.linear(lora_m, self.lora_dn_b[loc_idx]) * self.lora_scale).to(raw_out.dtype)

            if self.learnable_alpha is not None and loc_idx is not None:
                raw_out = raw_out * self.learnable_alpha[loc_idx].to(raw_out.dtype)
            elif self.alpha_scales is not None:
                raw_out = raw_out * self.alpha_scales[expert_idx].to(raw_out.dtype)

            w_tok = top_k_weights[token_idx, top_k_pos, None].float()
            weighted_out = raw_out.float() * w_tok
            # Out-of-place index_add stays strictly autograd-safe under gradient checkpointing.
            if self.training:
                final_hidden_states = final_hidden_states.index_add(0, token_idx, weighted_out)
            else:
                final_hidden_states.index_add_(0, token_idx, weighted_out)

            if collect and gated_buf is not None and unweighted_norms is not None:
                gated_buf[token_idx, top_k_pos] = weighted_out.detach()
                unweighted_norms[token_idx, top_k_pos] = raw_out.detach().float().norm(dim=-1)

        if collect and gated_buf is not None and unweighted_norms is not None:
            self.profiler.record_batch(
                layer_idx=self.layer_idx,
                top_idx=top_k_index.detach(),
                top_w=top_k_weights.detach().float(),
                gated_out=gated_buf,
                unweighted_norms=unweighted_norms,
            )

        return final_hidden_states.to(out_dtype)


class MaskedRouterWrapper(nn.Module):
    """Wrap Inkling2LoopTopKRouter to enforce expert subsets during zero-reload ablations."""

    def __init__(self, base_router: nn.Module) -> None:
        super().__init__()
        self.base_router = base_router
        self.keep_mask: Optional[torch.Tensor] = None  # [E] bool

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.keep_mask is None:
            return self.base_router(hidden_states)

        # Exact match to Inkling2LoopTopKRouter.forward + physical pruning renormalization!
        flat = hidden_states.float().reshape(-1, self.base_router.hidden_dim)
        logits = F.linear(flat, self.base_router.weight)
        scores = self.base_router.score_fn(logits)
        sel_scores = scores + self.base_router.e_score_correction_bias
        sel_scores = sel_scores.masked_fill(~self.keep_mask[None, :], -1e9)
        indices = torch.topk(sel_scores, self.base_router.top_k, dim=-1, sorted=False).indices
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return logits, weights * self.base_router.routed_scaling_factor, indices


class MoEStatsCollector:
    """Exact FP64 [P, E, E] output-Gram + REAP/LA-REAP/Freq online accumulator."""

    def __init__(self, num_layers: int, num_experts: int, loop_start: int, loop_end: int, num_passes: int, device: torch.device) -> None:
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.loop_start = loop_start
        self.loop_end = loop_end
        self.num_passes = num_passes
        self.active = False
        self.device = device
        self.pass_counter: List[int] = [0] * num_layers

        self.gram_flat: Dict[int, torch.Tensor] = {}
        self.counts: Dict[int, torch.Tensor] = {}
        self.gate_sum: Dict[int, torch.Tensor] = {}
        self.reap_mass: Dict[int, torch.Tensor] = {}
        self.target_energy: Dict[int, torch.Tensor] = {}
        self.norm2_sum: Dict[int, torch.Tensor] = {}

        for li in range(num_layers):
            n_p = num_passes if (loop_start <= li < loop_end) else 1
            self.gram_flat[li] = torch.zeros(n_p, num_experts * num_experts, dtype=torch.float64, device=device)
            self.counts[li] = torch.zeros(n_p, num_experts, dtype=torch.float64, device=device)
            self.gate_sum[li] = torch.zeros(n_p, num_experts, dtype=torch.float64, device=device)
            self.reap_mass[li] = torch.zeros(n_p, num_experts, dtype=torch.float64, device=device)
            self.target_energy[li] = torch.zeros(n_p, dtype=torch.float64, device=device)
            self.norm2_sum[li] = torch.zeros(n_p, num_experts, dtype=torch.float64, device=device)

    def reset_sequence_passes(self) -> None:
        self.pass_counter = [0] * self.num_layers

    @torch.no_grad()
    def record_batch(
        self,
        layer_idx: int,
        top_idx: torch.Tensor,
        top_w: torch.Tensor,
        gated_out: torch.Tensor,
        unweighted_norms: torch.Tensor,
    ) -> None:
        n_p = self.gram_flat[layer_idx].shape[0]
        pass_idx = self.pass_counter[layer_idx] % n_p
        self.pass_counter[layer_idx] += 1

        num_tokens, top_k, _ = gated_out.shape
        # Exact formula: per-token KxK Gram -> scatter into global [E, E] FP64 Gram!
        local_gram = torch.bmm(gated_out, gated_out.transpose(1, 2)).double()  # [B, K, K]
        row_idx = top_idx.unsqueeze(2).expand(num_tokens, top_k, top_k).reshape(-1)
        col_idx = top_idx.unsqueeze(1).expand(num_tokens, top_k, top_k).reshape(-1)
        flat_idx = row_idx * self.num_experts + col_idx
        self.gram_flat[layer_idx][pass_idx].scatter_add_(0, flat_idx, local_gram.reshape(-1))

        flat_e = top_idx.reshape(-1)
        ones = torch.ones_like(flat_e, dtype=torch.float64)
        self.counts[layer_idx][pass_idx].scatter_add_(0, flat_e, ones)
        self.gate_sum[layer_idx][pass_idx].scatter_add_(0, flat_e, top_w.double().reshape(-1))
        self.reap_mass[layer_idx][pass_idx].scatter_add_(0, flat_e, (top_w * unweighted_norms).double().reshape(-1))
        self.norm2_sum[layer_idx][pass_idx].scatter_add_(0, flat_e, gated_out.double().pow(2).sum(dim=-1).reshape(-1))
        self.target_energy[layer_idx][pass_idx] += gated_out.double().sum(dim=1).pow(2).sum()

    def export_stats(self) -> List[LayerProfileStats]:
        out: List[LayerProfileStats] = []
        for li in range(self.num_layers):
            n_p = self.gram_flat[li].shape[0]
            stats = LayerProfileStats(
                layer_idx=li,
                num_passes=n_p,
                num_experts=self.num_experts,
                gram=self.gram_flat[li].cpu().numpy().reshape(n_p, self.num_experts, self.num_experts),
                counts=self.counts[li].cpu().numpy(),
                gate_sum=self.gate_sum[li].cpu().numpy(),
                reap_mass=self.reap_mass[li].cpu().numpy(),
                target_energy=self.target_energy[li].cpu().numpy(),
                norm2_sum=self.norm2_sum[li].cpu().numpy(),
            )
            stats.validate()
            out.append(stats)
        return out


def _map_non_expert_key(src_key: str) -> Optional[str]:
    """Translate one upstream thinkingmachines/Inkling-2-Mini text key to Inkling2LoopForCausalLM."""
    if not src_key.startswith("model.llm."):
        return None
    if ".mlp.experts." in src_key:
        return None
    k = src_key[len("model.llm.") :]
    if k in ("middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries"):
        return None  # Handled together in loader via Inkling2LoopMergeMessageQueries.
    if k == "embed.weight":
        return "model.embed_tokens.weight"
    if k == "embed_norm.weight":
        return "model.embed_norm.weight"
    if k == "unembed.weight":
        return "lm_head.weight"
    if k == "final_norm.weight":
        return "model.norm.weight"
    if k == "final_attn_res.query":
        return "model.final_attn_res.query"
    if k.startswith("attn_res.attn_queries."):
        return "model.attn_res.attn_queries." + k.split(".")[-1]
    return "model." + k


def load_packed_inkling2_text_model(model_id: str, device: torch.device = torch.device("cuda:0")) -> Tuple[Any, Any, Dict[str, Any]]:
    """Load full unpruned 128E Inkling-2-Mini text model packed in ~18 GB GPU VRAM.

    Reuses transformers' exact `get_model_conversion_mapping` rules for all non-expert
    tensors while keeping NVFP4/MXFP8 expert weights packed on GPU.
    """
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer, Inkling2LoopForCausalLM
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.core_model_loading import Inkling2LoopMergeMessageQueries, Inkling2UnpadVocab

    snap_dir = Path(
        snapshot_download(
            model_id,
            allow_patterns=["model-00001-of-00001.safetensors", "config.json", "generation_config.json", "tokenizer*", "tiktoken/*", "special_tokens_map.json", "chat_template.jinja"],
        )
    )
    cfg = AutoConfig.from_pretrained(str(snap_dir))
    text_cfg = cfg.text_config
    tokenizer = AutoTokenizer.from_pretrained(str(snap_dir))

    # Step 1: Instantiate empty text-only model on meta device (zero RAM waste), then materialize on GPU.
    with torch.device("meta"):
        model = Inkling2LoopForCausalLM(text_cfg)

    # Step 2: Apply exact non-expert conversions using transformers' own mapping rules!
    st_path = snap_dir / "model-00001-of-00001.safetensors"
    param_dict = dict(model.named_parameters())
    buf_dict = dict(model.named_buffers())
    target_names = set(param_dict.keys()) | set(buf_dict.keys())

    lut = build_byte_to_e2m1_lut(device)
    loaded_non_expert: Dict[str, torch.Tensor] = {}
    hf_to_upstream: Dict[str, str] = {}

    with safe_open(str(st_path), framework="pt", device="cpu") as sf:
        all_keys = set(sf.keys())

        # Merge cross-pass message queries using official op.
        q1 = sf.get_tensor("model.llm.middle_cycle_cross_pass_queries")
        q2 = sf.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries")
        merged = Inkling2LoopMergeMessageQueries().convert(
            {"a": q1, "b": q2}, ["a", "b"], ["model.message_input.query"]
        )["model.message_input.query"]
        loaded_non_expert["model.message_input.query"] = merged

        # Load & unpad lm_head using official op.
        raw_unembed = sf.get_tensor("model.llm.unembed.weight")
        loaded_non_expert["lm_head.weight"] = raw_unembed[: text_cfg.unpadded_vocab_size].contiguous()

        # Apply exact transformers regex + Inkling2IndexOffsetWeightRename ops FIRST,
        # never shifting attn_queries.0..22 onto layer 0!
        from transformers.core_model_loading import WeightRenaming
        conversions = get_model_conversion_mapping(model)
        rename_ops = [c for c in conversions if type(c).__name__ in ("WeightRenaming", "Inkling2IndexOffsetWeightRename")]

        def _convert_single_key(src_k: str) -> str:
            short_k = src_k[len("model.llm.") :]
            # Explicit official rules for cross-pass / attn_res index-offset queries:
            m_aq = re.fullmatch(r"attn_res\.attn_queries\.(\d+)", short_k)
            if m_aq:
                return f"model.layers.{int(m_aq.group(1)) + 1}.attention_input.query"
            m_mq = re.fullmatch(r"attn_res\.mlp_queries\.(\d+)", short_k)
            if m_mq:
                return f"model.layers.{int(m_mq.group(1))}.mlp_input.query"
            if short_k == "attn_res.output_query":
                return "model.final_input.query"
            cur = short_k
            for op in rename_ops:
                if hasattr(op, "convert") and type(op).__name__ == "Inkling2IndexOffsetWeightRename":
                    for src_p, tgt_p in zip(op.source_patterns, op.target_patterns):
                        if re.search(src_p, cur):
                            res = op.convert({cur: None}, [src_p], [tgt_p])
                            cur = next(iter(res.keys()))
                else:
                    for src_p, tgt_p in zip(op.source_patterns, op.target_patterns):
                        if re.search(src_p, cur):
                            cur = re.sub(src_p, tgt_p, cur)
            return cur if cur.startswith("model.") else ("model." + cur)

        used_src_keys = {
            "model.llm.middle_cycle_cross_pass_queries",
            "model.llm.middle_cycle_cross_pass_kv_queries",
            "model.llm.unembed.weight",
        }
        for src_key in sorted(all_keys):
            if not src_key.startswith("model.llm.") or ".mlp.experts." in src_key:
                continue
            if src_key in used_src_keys:
                continue
            short = src_key[len("model.llm.") :]
            cand_official = _convert_single_key(src_key)
            cand_manual = "model." + short
            cand_manual = cand_manual.replace("embed.weight", "embed_tokens.weight")
            cand_manual = cand_manual.replace("controllers.attn.", "q_message_gate.")
            cand_manual = cand_manual.replace("controllers.k.", "k_message_gate.")
            cand_manual = cand_manual.replace("controllers.v.", "v_message_gate.")
            cand_manual = cand_manual.replace("controllers.mlp.", "mlp_message_gate.")
            cand_manual = cand_manual.replace("_message_gate.down_weight", "_message_gate.down_proj.weight")
            cand_manual = cand_manual.replace("_message_gate.gain_weight", "_message_gate.message_gate_proj.weight")
            cand_manual = cand_manual.replace("_message_gate.forget_weight", "_message_gate.forget_gate_proj.weight")
            cand_manual = cand_manual.replace(".mlp.gate.bias", ".mlp.gate.e_score_correction_bias")

            hit_name = None
            for mv in (cand_official, cand_manual):
                if mv in target_names and mv not in loaded_non_expert:
                    hit_name = mv
                    break
            if hit_name is not None:
                loaded_non_expert[hit_name] = sf.get_tensor(src_key)
                hf_to_upstream[hit_name] = src_key
                used_src_keys.add(src_key)

        unused_llm = sorted(
            k for k in all_keys
            if k.startswith("model.llm.") and ".mlp.experts." not in k and k not in used_src_keys
        )
        unresolved = sorted(
            tn for tn in target_names
            if tn not in loaded_non_expert
            and ".mlp.experts." not in tn
            and not tn.endswith(".inv_freq")
        )
        print(f"[loader] Mapped {len(loaded_non_expert)} non-expert tensors | unused_src={len(unused_llm)} | unresolved_tgt={len(unresolved)}", flush=True)
        if unresolved or unused_llm:
            print(f"[loader] unresolved={unresolved[:15]}", flush=True)
            print(f"[loader] unused_src={unused_llm[:15]}", flush=True)
            raise RuntimeError(f"Key mismatch: unresolved={len(unresolved)}, unused_src={len(unused_llm)}")

        # Step 3: Swap meta expert placeholders with PackedInkling2Experts BEFORE to_empty()
        # so PyTorch never allocates 50-96 GB of dummy dense expert buffers on GPU!
        total_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        cpu_offload_start = 24 if total_vram_gb >= 20.0 else 8
        if cpu_offload_start < text_cfg.num_hidden_layers:
            print(
                f"[loader] Low-VRAM GPU ({total_vram_gb:.1f} GiB): staging packed experts for "
                f"layers {cpu_offload_start}..{text_cfg.num_hidden_layers - 1} in pinned CPU RAM",
                flush=True,
            )
        for li in range(text_cfg.num_hidden_layers):
            prefix = f"model.llm.layers.{li}.mlp.experts"
            exp_dev = device if li < cpu_offload_start else torch.device("cpu")
            pin = (exp_dev.type == "cpu")
            w13_w = sf.get_tensor(f"{prefix}.w13_weight").to(device=exp_dev, non_blocking=(not pin))
            w13_s = sf.get_tensor(f"{prefix}.w13_weight_scale").to(device=exp_dev, non_blocking=(not pin))
            if pin:
                w13_w = w13_w.pin_memory()
                w13_s = w13_s.pin_memory()
            amax_k = f"{prefix}.w13_weight_amax"
            w13_a = sf.get_tensor(amax_k).to(device=exp_dev) if amax_k in all_keys else None
            w13_d = sf.get_tensor(f"{prefix}.w13_weight_outer_scale_denominator").to(device=exp_dev) if amax_k in all_keys else None

            w2_w = sf.get_tensor(f"{prefix}.w2_weight").to(device=exp_dev, non_blocking=(not pin))
            w2_s = sf.get_tensor(f"{prefix}.w2_weight_scale").to(device=exp_dev, non_blocking=(not pin))
            if pin:
                w2_w = w2_w.pin_memory()
                w2_s = w2_s.pin_memory()
            amax2_k = f"{prefix}.w2_weight_amax"
            w2_a = sf.get_tensor(amax2_k).to(device=exp_dev) if amax2_k in all_keys else None
            w2_d = sf.get_tensor(f"{prefix}.w2_weight_outer_scale_denominator").to(device=exp_dev) if amax2_k in all_keys else None

            orig_exp = model.model.layers[li].mlp.experts
            packed = PackedInkling2Experts(
                layer_idx=li,
                num_experts=text_cfg.n_routed_experts,
                hidden_dim=text_cfg.hidden_size,
                intermediate_dim=text_cfg.intermediate_size,
                act_fn=orig_exp.act_fn,
                w13_weight=w13_w,
                w13_scale=w13_s,
                w13_amax=w13_a,
                w13_denom=w13_d,
                w2_weight=w2_w,
                w2_scale=w2_s,
                w2_amax=w2_a,
                w2_denom=w2_d,
                lut=lut,
            )
            model.model.layers[li].mlp.experts = packed
            model.model.layers[li].mlp.gate = MaskedRouterWrapper(model.model.layers[li].mlp.gate)
            del orig_exp

        # Step 4: Replace ONLY non-expert meta tensors with exact source dtypes on GPU
        # (BF16 projections/embeddings stay BF16; FP32 routers/norms/queries stay FP32).
        def _set_submodule_tensor(root: nn.Module, dotted_name: str, tensor: torch.Tensor, is_param: bool) -> None:
            parts = dotted_name.split(".")
            parent = root
            for part in parts[:-1]:
                parent = getattr(parent, part)
            leaf = parts[-1]
            if is_param:
                setattr(parent, leaf, nn.Parameter(tensor, requires_grad=False))
            else:
                parent.register_buffer(leaf, tensor, persistent=True)

        with torch.no_grad():
            for name, param in list(model.named_parameters()):
                if name in loaded_non_expert:
                    src_t = loaded_non_expert[name]
                    # Keep BF16 projections compact; promote fp32-sensitive ops (message gates, routers, norms, queries, conv weights excluding BF16 weight_proj).
                    needs_fp32 = any(tok in name for tok in ("_message_gate.", ".mlp.gate.", "norm", ".query", "clip", "convolution"))
                    if "weight_proj" in name:
                        needs_fp32 = False
                    tgt_dtype = torch.float32 if needs_fp32 else src_t.dtype
                    _set_submodule_tensor(model, name, src_t.to(device=device, dtype=tgt_dtype), is_param=True)
            # Also handle masked router wrapper prefix cleanly.
            for li in range(text_cfg.num_hidden_layers):
                r_base = model.model.layers[li].mlp.gate.base_router
                wk = f"model.layers.{li}.mlp.gate.weight"
                bk = f"model.layers.{li}.mlp.gate.e_score_correction_bias"
                if wk in loaded_non_expert:
                    r_base.weight = nn.Parameter(loaded_non_expert[wk].to(device=device, dtype=torch.float32), requires_grad=False)
                if bk in loaded_non_expert:
                    r_base.register_buffer("e_score_correction_bias", loaded_non_expert[bk].to(device=device, dtype=torch.float32), persistent=True)
            for name, buf in list(model.named_buffers()):
                if name in loaded_non_expert:
                    src_t = loaded_non_expert[name]
                    tgt_dtype = torch.float32 if any(tok in name for tok in ("bias", "scale", "norm")) else src_t.dtype
                    _set_submodule_tensor(model, name, src_t.to(device=device, dtype=tgt_dtype), is_param=False)
        del loaded_non_expert
        gc.collect()
        meta_left = [n for n, p in model.named_parameters() if p.is_meta]
        meta_bufs = [n for n, b in model.named_buffers() if b.is_meta]
        if meta_left or meta_bufs:
            raise RuntimeError(f"Unmaterialized meta tensors left: params={meta_left[:10]} bufs={meta_bufs[:10]}")

    torch.cuda.empty_cache()
    vram_gb = torch.cuda.memory_allocated(device) / 1e9
    print(f"[loader] Packed 128E Inkling-2-Mini loaded on {device} | allocated={vram_gb:.2f} GB", flush=True)
    model.eval()
    return model, tokenizer, {
        "snap_dir": str(snap_dir),
        "text_cfg": text_cfg,
        "st_path": str(st_path),
        "hf_to_upstream": hf_to_upstream,
    }


def build_decontaminated_corpus(
    tokenizer: Any,
    num_cal_seqs: int = 128,
    num_val_seqs: int = 32,
    seq_len: int = 512,
    seed: int = 42,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Assemble balanced Code + Math + Reasoning + Tool + Prose windows with 13-gram decon."""
    from datasets import load_dataset

    rng = np.random.default_rng(seed)
    forbidden: set[tuple[str, ...]] = set()

    def _norm_words(text: str) -> List[str]:
        return re.findall(r"[a-z0-9_]+", text.lower())

    def _add_ngrams(text: str, n: int = 13) -> None:
        words = _norm_words(text)
        for idx in range(0, max(0, len(words) - n + 1)):
            forbidden.add(tuple(words[idx : idx + n]))

    for loader in (
        lambda: (r["prompt"] + " " + r["canonical_solution"] for r in load_dataset("openai/openai_humaneval", split="test")),
        lambda: (r["question"] for r in load_dataset("openai/gsm8k", "main", split="test")),
        lambda: (r["text"] for r in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test") if r["text"].strip()),
    ):
        try:
            for txt in loader():
                _add_ngrams(txt, 13)
        except Exception as exc:
            print(f"[decon] warn: {exc}", flush=True)
    print(f"[decon] {len(forbidden):,} forbidden 13-grams ready", flush=True)

    def _is_clean(text: str, n: int = 13) -> bool:
        words = _norm_words(text)
        if len(words) < 35:
            return False
        for idx in range(0, max(0, len(words) - n + 1), 4):
            if tuple(words[idx : idx + n]) in forbidden:
                return False
        return True

    domain_texts: Dict[str, List[str]] = defaultdict(list)

    def _collect(domain: str, it: Iterable[str], cap: int) -> None:
        cnt = 0
        for raw in it:
            if not raw or len(raw) < 160:
                continue
            txt = raw[:7000]
            if _is_clean(txt):
                domain_texts[domain].append(txt)
                cnt += 1
                if cnt >= cap:
                    break
        print(f"[corpus] {domain}: {cnt} clean docs", flush=True)

    try:
        ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
        _collect("code", (f"{r.get('instruction','')}\n\n```python\n{r.get('output','')}\n```" for r in ds), 350)
    except Exception as exc:
        print(f"[corpus] code err: {exc}", flush=True)
    try:
        ds = load_dataset("openai/gsm8k", "main", split="train", streaming=True)
        _collect("math", (f"Question: {r['question']}\nSolution: {r['answer']}" for r in ds), 350)
    except Exception as exc:
        print(f"[corpus] math err: {exc}", flush=True)
    try:
        ds = load_dataset("NousResearch/hermes-function-calling-v1", split="train", streaming=True)
        _collect("tool", ("\n".join(f"{m.get('from','')}: {m.get('value','')}" for m in r.get("conversations", [])) for r in ds), 300)
    except Exception as exc:
        print(f"[corpus] tool err: {exc}", flush=True)
    try:
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        _collect("prose", (str(r["text"]) for r in ds if len(str(r["text"])) > 220), 400)
    except Exception as exc:
        print(f"[corpus] prose err: {exc}", flush=True)
    try:
        ds = load_dataset("open-r1/Mixture-of-Thoughts", "math", split="train", streaming=True)
        _collect("reasoning", ("\n".join(str(m.get("content", "")) for m in r.get("messages", [])) for r in ds), 120)
    except Exception as exc:
        print(f"[corpus] reasoning err: {exc}", flush=True)

    domain_windows: Dict[str, List[List[int]]] = {}
    for dom, docs in domain_texts.items():
        rng.shuffle(docs)
        buf: List[int] = []
        wins: List[List[int]] = []
        for doc in docs:
            ids = tokenizer.encode(doc, add_special_tokens=False)
            if not ids:
                continue
            buf.extend(ids)
            if tokenizer.eos_token_id is not None:
                buf.append(int(tokenizer.eos_token_id))
            while len(buf) >= seq_len:
                wins.append(buf[:seq_len])
                buf = buf[seq_len:]
        rng.shuffle(wins)
        domain_windows[dom] = wins
        print(f"[corpus] {dom}: {len(wins)} windows", flush=True)

    domains = sorted(k for k, v in domain_windows.items() if v)
    val_seqs: List[List[int]] = []
    cal_seqs: List[List[int]] = []
    v_per = max(1, math.ceil(num_val_seqs / len(domains)))
    for dom in domains:
        wins = domain_windows[dom]
        nv = min(v_per, max(1, len(wins) // 5))
        val_seqs.extend(wins[:nv])
        domain_windows[dom] = wins[nv:]

    ptr = 0
    while len(cal_seqs) < num_cal_seqs:
        progressed = False
        for dom in domains:
            wins = domain_windows[dom]
            if ptr < len(wins):
                cal_seqs.append(wins[ptr])
                progressed = True
                if len(cal_seqs) >= num_cal_seqs:
                    break
        if not progressed:
            break
        ptr += 1

    val_seqs = val_seqs[:num_val_seqs]
    print(f"[corpus] Split: cal={len(cal_seqs)}, val={len(val_seqs)} (seq_len={seq_len})", flush=True)
    return cal_seqs, val_seqs


def set_pruning_mask(model: Any, results_by_layer: Optional[Dict[int, Any]], num_experts: int, device: torch.device, use_alphas: bool) -> None:
    """Apply or clear zero-reload pruning masks + optional Ridge alpha_scales across all layers."""
    for li, layer in enumerate(model.model.layers):
        router: MaskedRouterWrapper = layer.mlp.gate
        exp: PackedInkling2Experts = layer.mlp.experts
        if results_by_layer is None:
            router.keep_mask = None
            exp.alpha_scales = None
        else:
            res = results_by_layer[li]
            mask = torch.zeros(num_experts, dtype=torch.bool, device=device)
            mask[res.keep_indices] = True
            router.keep_mask = mask
            if use_alphas:
                alpha_t = torch.ones(num_experts, dtype=torch.float32, device=device)
                for gid, aval in zip(res.keep_indices, res.alpha_scales):
                    alpha_t[gid] = float(aval)
                exp.alpha_scales = alpha_t
            else:
                exp.alpha_scales = None


@torch.no_grad()
def eval_kld_and_ppl(
    model: Any,
    val_seqs: List[List[int]],
    teacher_logprobs: Optional[List[torch.Tensor]] = None,
    device: torch.device = torch.device("cuda:0"),
) -> Dict[str, Any]:
    """Compute exact full-vocab Forward KL(teacher || student), Top-1 agreement, and NLL/PPL."""
    model.eval()
    kld_sum = 0.0
    nll_sum = 0.0
    top1_hits = 0
    total_toks = 0
    t_out_list: List[torch.Tensor] = [] if teacher_logprobs is None else teacher_logprobs

    for idx, seq in enumerate(val_seqs):
        inp = torch.tensor([seq], dtype=torch.long, device=device)
        out = model(input_ids=inp)
        logits = out.logits[:, :-1, :].float()  # [1, T-1, V]
        targets = inp[:, 1:]  # [1, T-1]
        log_q = F.log_softmax(logits, dim=-1)
        nll = F.nll_loss(log_q.reshape(-1, log_q.shape[-1]), targets.reshape(-1), reduction="sum")
        nll_sum += float(nll.item())
        tok_cnt = int(targets.numel())
        total_toks += tok_cnt

        if teacher_logprobs is None:
            t_out_list.append(log_q.squeeze(0).to(torch.float16).cpu())
            top1_hits += tok_cnt
        else:
            log_p = teacher_logprobs[idx].to(device=device, dtype=torch.float32)  # [T-1, V]
            p = torch.exp(log_p)
            kl = (p * (log_p - log_q.squeeze(0))).sum(dim=-1).sum()
            kld_sum += float(kl.item())
            t_top1 = log_p.argmax(dim=-1)
            s_top1 = log_q.squeeze(0).argmax(dim=-1)
            top1_hits += int((t_top1 == s_top1).sum().item())

    mean_nll = nll_sum / max(1, total_toks)
    metrics = {
        "n_seqs": len(val_seqs),
        "n_toks": total_toks,
        "mean_nll": round(mean_nll, 5),
        "ppl": round(math.exp(min(mean_nll, 20.0)), 4),
        "mean_kld": round(kld_sum / max(1, total_toks), 5) if teacher_logprobs is not None else 0.0,
        "top1_pct": round(100.0 * top1_hits / max(1, total_toks), 3),
    }
    return {"metrics": metrics, "teacher_logprobs": t_out_list if teacher_logprobs is None else None}


def run_probe(model_id: str) -> None:
    device = torch.device("cuda:0")
    model, tokenizer, meta = load_packed_inkling2_text_model(model_id, device)
    # Parity check on greedy prompt!
    prompt = "Write a Python function to compute the nth Fibonacci number:\n```python\ndef fib(n: int) -> int:\n"
    inp = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        gen = model.generate(**inp, max_new_tokens=64, do_sample=False)
    print("[probe] Greedy output:\n" + tokenizer.decode(gen[0], skip_special_tokens=False), flush=True)
    print(f"[probe] Peak VRAM: {torch.cuda.max_memory_allocated(device)/1e9:.2f} GB", flush=True)


def run_profile_and_ablate(args: argparse.Namespace) -> None:
    device = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_path = out_dir / "inkling_stats.npz"
    val_path = out_dir / "val_seqs.json"
    cal_path = out_dir / "cal_seqs.json"

    model, tokenizer, meta = load_packed_inkling2_text_model(args.model_id, device)
    text_cfg = meta["text_cfg"]

    if val_path.exists() and cal_path.exists():
        cal_seqs = json.loads(cal_path.read_text(encoding="utf-8"))
        val_seqs = json.loads(val_path.read_text(encoding="utf-8"))
        print(f"[corpus] Reused cached split cal={len(cal_seqs)} val={len(val_seqs)}", flush=True)
    else:
        cal_seqs, val_seqs = build_decontaminated_corpus(
            tokenizer, num_cal_seqs=args.num_cal_seqs, num_val_seqs=args.num_val_seqs, seq_len=args.seq_len
        )
        cal_path.write_text(json.dumps(cal_seqs), encoding="utf-8")
        val_path.write_text(json.dumps(val_seqs), encoding="utf-8")

    # Stage 1: Exact FP64 Gram + REAP/LA-REAP/Freq profiling.
    if stats_path.exists() and not args.reprofile:
        stats_list = load_layer_stats_npz(str(stats_path))
        print(f"[profile] Loaded existing stats from {stats_path}", flush=True)
    else:
        collector = MoEStatsCollector(
            num_layers=text_cfg.num_hidden_layers,
            num_experts=text_cfg.n_routed_experts,
            loop_start=text_cfg.loop_layer_index_start,
            loop_end=text_cfg.loop_layer_index_end,
            num_passes=text_cfg.loop_num_passes,
            device=device,
        )
        for li in range(text_cfg.num_hidden_layers):
            model.model.layers[li].mlp.experts.profiler = collector
        collector.active = True
        t0 = time.time()
        with torch.no_grad():
            for idx, seq in enumerate(cal_seqs):
                collector.reset_sequence_passes()
                inp = torch.tensor([seq], dtype=torch.long, device=device)
                # Skip unused [1, T, 200k] lm_head matmul during profiling.
                model(input_ids=inp, logits_to_keep=1)
                if (idx + 1) % 16 == 0 or idx + 1 == len(cal_seqs):
                    print(f"  [profile] {idx+1}/{len(cal_seqs)} seqs | {time.time()-t0:.1f}s | vram={torch.cuda.memory_allocated(device)/1e9:.2f}G", flush=True)
        collector.active = False
        for li in range(text_cfg.num_hidden_layers):
            model.model.layers[li].mlp.experts.profiler = None
        stats_list = collector.export_stats()
        save_layer_stats_npz(stats_list, str(stats_path))
        print(f"[profile] Saved {stats_path} ({stats_path.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)
        del collector
        torch.cuda.empty_cache()

    if args.stage == "profile":
        return

    # Stage 2: Exact apples-to-apples ablation across all 8 methods vs unpruned 128E teacher!
    set_pruning_mask(model, None, text_cfg.n_routed_experts, device, use_alphas=False)
    # Limit full-vocab teacher cache to args.ablate_val_seqs to stay comfortably inside 56 GB RAM.
    sub_val = val_seqs[: args.ablate_val_seqs]
    print(f"[ablate] Computing unpruned 128E full-vocab teacher baseline on {len(sub_val)} held-out seqs...", flush=True)
    base_res = eval_kld_and_ppl(model, sub_val, teacher_logprobs=None, device=device)
    teacher_lp = base_res["teacher_logprobs"]
    print(f"[ablate] BASELINE 128E: {base_res['metrics']}", flush=True)

    methods = [
        ("freq", False),
        ("reap_mean", False),
        ("reap_mass", False),
        ("la_reap_mean", False),
        ("la_reap_mass", False),
        ("la_reap_hybrid", False),
        ("maple_v2_gram", False),
        ("maple_v2_ridge", False),
        ("maple_v2_ridge", True),
    ]
    k_values = [int(x) for x in args.k_values.split(",") if x.strip()]
    all_results: Dict[str, Any] = {"baseline_128e": base_res["metrics"], "runs": []}

    # Save exact per-layer cross-pass Top-32 routing overlap for the report.
    pass_overlap = {}
    for st in stats_list:
        if st.num_passes >= 2:
            top0 = set(np.argsort(-st.counts[0])[:32].tolist())
            top_last = set(np.argsort(-st.counts[-1])[:32].tolist())
            jacc = len(top0 & top_last) / max(1, len(top0 | top_last))
            pass_overlap[str(st.layer_idx)] = round(jacc, 4)
    all_results["cross_pass_top32_jaccard"] = pass_overlap
    if pass_overlap:
        print(f"[diag] Cross-pass Top-32 Jaccard (pass 0 vs last): {pass_overlap}", flush=True)

    for k in k_values:
        print(f"\n=== ABLATION k={k}/{text_cfg.n_routed_experts} ===", flush=True)
        for method, use_alphas in methods:
            label = f"{method}{'_comp' if use_alphas else ''}_k{k}"
            t1 = time.time()
            per_layer = {}
            mean_err_raw = 0.0
            mean_err_comp = 0.0
            all_alphas = []
            for st in stats_list:
                res = solve_layer_pruning(
                    st,
                    target_experts=k,
                    method=method,
                    normalize_passes=True,
                    ridge_lambda=args.ridge_lambda,
                    alpha_min=0.75,
                    alpha_max=1.35,
                )
                per_layer[st.layer_idx] = res
                mean_err_raw += res.relative_error_raw
                mean_err_comp += res.relative_error_comp
                all_alphas.extend(res.alpha_scales)
            mean_err_raw /= len(stats_list)
            mean_err_comp /= len(stats_list)

            set_pruning_mask(model, per_layer, text_cfg.n_routed_experts, device, use_alphas=use_alphas)
            ev = eval_kld_and_ppl(model, sub_val, teacher_logprobs=teacher_lp, device=device)["metrics"]
            row = {
                "label": label,
                "method": method,
                "k": k,
                "use_alphas": use_alphas,
                "gram_err_raw": round(mean_err_raw, 5),
                "gram_err_comp": round(mean_err_comp, 5),
                "alpha_min": round(float(min(all_alphas)), 4),
                "alpha_med": round(float(np.median(all_alphas)), 4),
                "alpha_max": round(float(max(all_alphas)), 4),
                "elapsed_s": round(time.time() - t1, 1),
                **ev,
            }
            all_results["runs"].append(row)
            print(
                f"  {label:24s} | KLD={row['mean_kld']:.4f} | Top1={row['top1_pct']:5.2f}% | "
                f"PPL={row['ppl']:7.3f} | GramErr={row['gram_err_comp' if use_alphas else 'gram_err_raw']:.4f} | "
                f"alpha=[{row['alpha_min']:.2f},{row['alpha_med']:.2f},{row['alpha_max']:.2f}] | {row['elapsed_s']}s",
                flush=True,
            )

            # Save pruning map for MAPLE v2 ridge and LA-REAP hybrid so later stages can compare cleanly.
            if method in ("maple_v2_ridge", "maple_v2_gram", "la_reap_hybrid") and (not use_alphas or method == "maple_v2_ridge"):
                map_file = out_dir / f"map_{label}.json"
                alpha_file = out_dir / f"alphas_{label}.json"
                map_file.write_text(json.dumps({str(li): r.keep_indices for li, r in per_layer.items()}, indent=2), encoding="utf-8")
                alpha_file.write_text(json.dumps({str(li): r.alpha_scales for li, r in per_layer.items()}, indent=2), encoding="utf-8")

        (out_dir / "ablation_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    print(f"\n[ablate] COMPLETE -> {out_dir / 'ablation_results.json'}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["probe", "profile", "ablate"], default="probe")
    p.add_argument("--model-id", default=MODEL_ID)
    p.add_argument("--out-dir", default="/content/maple_v2_work")
    p.add_argument("--num-cal-seqs", type=int, default=128)
    p.add_argument("--num-val-seqs", type=int, default=32)
    p.add_argument("--ablate-val-seqs", type=int, default=24)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--k-values", default="64,80,96")
    p.add_argument("--ridge-lambda", type=float, default=1e-3)
    p.add_argument("--reprofile", action="store_true")
    args = p.parse_args()

    if args.stage == "probe":
        run_probe(args.model_id)
    else:
        run_profile_and_ablate(args)
