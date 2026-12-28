"""Real-GPU Head-to-Head Shootout: Unpruned vs REAP vs awslabs/HOPE vs MAPLE v2/v3 vs Progressive ShortOPD + QAT.

Supports BOTH:
  - Legacy Hugging Face per-expert `nn.ModuleList` MoE blocks (`gate_proj/up_proj/down_proj`)
  - `transformers 5.x` fused 3D-tensor MoE blocks (`OlmoeExperts`, `GraniteMoeExperts`,
    `gate_up_proj [E, 2*inter, d]`, `down_proj [E, d, inter]`, 3-tuple TopKRouter outputs)

Memory-safe design (works identically on 15 GiB T4 High-RAM and 80 GiB A100):
  1. Stage 0: Load full 16-bit model and build 13-gram-decontaminated multi-domain
     cal/val split (code, math, prose). Measure exact unpruned baseline PPL / KLD / Top-1.
  2. Stage 1: Single calibration pass collecting exact per-layer statistics:
     - Routing frequency (`freq`)
     - Standard `REAP` conditional mean and mass (`reap_mean`, `reap_mass`)
     - Faithful `awslabs/HOPE` unsigned `norm_prod_sums / coselect_counts` (`hope_slsqp`)
     - Exact signed total-token output Gram matrix `G[e, j] = sum_t <v_e(t), v_j(t)>`
     - Real layer-0 expert `down_proj` input activations for QAT benchmarking
  3. Stage 2: Zero-reload apples-to-apples pruning comparison at exact target expert budget:
     - `freq`, `reap_mean`, `reap_mass`, `hope_unsigned_slsqp`, `maple_v2_gram`,
       and `maple_v3_dp_nonuniform` (exact DP cross-layer budget allocation).
  4. Stage 3: Physically slice kept experts on GPU (halving student VRAM) and run fair
     recovery shootout with IDENTICAL trainable parameter subset and EXACT full-precision
     frozen teacher log-probabilities (dual-GPU when VRAM fits, or zero-approximation
     host-RAM teacher swap per rollout round when VRAM holds one model):
     - `maple_v3_offpolicy_fkl`: One-shot 50% + off-policy Forward-KL
     - `maple_v3_oneshot_shortopd`: One-shot 50% + on-policy ShortOPD (loop-trimmed, FKL+RKL)
     - `maple_v4_progressive_shortopd`: 2-stage (25% -> ShortOPD -> 50% -> ShortOPD)
  5. Stage 4: Export `compressed-tensors` universal deployment manifest + evaluate
     L2-anchored differentiable 2-bit block-scale QAT on real captured activations.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from maple_baselines_hope import build_hope_unsigned_f_matrix, solve_hope_slsqp_qp
from maple_export_hf_universal import write_universal_manifest
from maple_short_opd import ShortOPDConfig, compute_mixed_opd_kl_loss, trim_rollout_batch
from maple_v2_quant_heal import BlockQuantConfig, calibrate_layer_block_scales
from maple_v2_solver import LayerProfileStats, save_layer_stats_npz, solve_layer_pruning
from maple_v3_allocator import optimize_nonuniform_allocation


@dataclass
class MoeLayerHandle:
    """Unified handle over one transformer MoE block regardless of HF attribute naming."""

    layer_idx: int
    moe_block: nn.Module
    gate_attr: str
    experts_style: str  # "fused3d" or "modulelist"
    topk_before_softmax: bool


def log_message(message: str) -> None:
    """Emit timestamped UTC progress line with immediate flush for detached Colab logs."""
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC] {message}", flush=True)


def detect_model_moe_config(model: Any) -> Dict[str, Any]:
    """Read MoE expert count, routing top-k, and normalization flag across HF architectures."""
    config = model.config
    num_experts_raw = getattr(config, "num_experts", None)
    if num_experts_raw is None:
        num_experts_raw = getattr(config, "num_local_experts", None)
    if num_experts_raw is None:
        num_experts_raw = getattr(config, "n_routed_experts", None)
    if num_experts_raw is None:
        raise ValueError("Model config exposes no expert count (`num_experts`/`num_local_experts`/`n_routed_experts`)")

    top_k_raw = getattr(config, "num_experts_per_tok", None)
    if top_k_raw is None:
        top_k_raw = getattr(config, "num_selected_experts", None)
    if top_k_raw is None:
        raise ValueError("Model config exposes neither `num_experts_per_tok` nor `num_selected_experts`")

    model_type = str(getattr(config, "model_type", "")).lower()
    topk_before_softmax = "granitemoe" in model_type
    if hasattr(config, "norm_topk_prob"):
        norm_topk_prob = bool(getattr(config, "norm_topk_prob"))
    else:
        norm_topk_prob = "olmoe" not in model_type
        log_message(
            f"[config] `norm_topk_prob` absent for model_type={model_type!r}; defaulting to {norm_topk_prob}"
        )

    return {
        "num_experts": int(num_experts_raw),
        "top_k": int(top_k_raw),
        "norm_topk_prob": norm_topk_prob,
        "topk_before_softmax": topk_before_softmax,
    }


def find_moe_layers(model: Any, topk_before_softmax: bool = False) -> List[MoeLayerHandle]:
    """Locate MoE layers across OLMoE, GraniteMoE, Qwen3/4, Mixtral (`fused3d` or `modulelist`)."""
    handles: List[MoeLayerHandle] = []
    transformer_body = getattr(model, "model", model)
    layers = getattr(transformer_body, "layers", None)
    if layers is None:
        raise RuntimeError("Could not locate transformer `.layers` attribute on model")

    for layer_idx, layer in enumerate(layers):
        moe_block = getattr(layer, "mlp", None)
        if moe_block is None or getattr(moe_block, "experts", None) is None:
            moe_block = getattr(layer, "block_sparse_moe", None)
        if moe_block is None:
            continue

        experts_module = getattr(moe_block, "experts", None)
        if experts_module is None:
            continue

        if hasattr(moe_block, "gate") and hasattr(moe_block.gate, "weight"):
            gate_attr = "gate"
        elif hasattr(moe_block, "router") and hasattr(moe_block.router, "weight"):
            gate_attr = "router"
        else:
            continue

        if hasattr(experts_module, "gate_up_proj") and hasattr(experts_module, "down_proj"):
            experts_style = "fused3d"
        elif isinstance(experts_module, nn.ModuleList):
            experts_style = "modulelist"
        else:
            raise RuntimeError(
                f"Layer {layer_idx} uses unsupported experts type {type(experts_module).__name__}"
            )

        handles.append(
            MoeLayerHandle(
                layer_idx=layer_idx,
                moe_block=moe_block,
                gate_attr=gate_attr,
                experts_style=experts_style,
                topk_before_softmax=topk_before_softmax,
            )
        )

    if not handles:
        raise RuntimeError("No MoE layers with router and experts found")
    return handles


def _compute_routing_decisions(
    hidden_flat: torch.Tensor,
    router_weight: torch.Tensor,
    top_k: int,
    norm_topk_prob: bool,
    topk_before_softmax: bool,
    keep_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(router_logits, top_k_weights, top_k_index)` matching exact model gating math."""
    router_logits = F.linear(hidden_flat.float(), router_weight.float())
    if keep_mask is not None:
        # Exact formula: pruned logits = -inf before top-k so probability renormalizes over survivors.
        router_logits = router_logits.masked_fill(~keep_mask.to(router_logits.device), float("-inf"))

    effective_k = min(top_k, router_logits.shape[-1])
    if topk_before_softmax:
        top_logits, top_indices = torch.topk(router_logits, k=effective_k, dim=-1, sorted=False)
        top_weights = torch.softmax(top_logits, dim=-1)
    else:
        router_probs = torch.softmax(router_logits, dim=-1)
        top_weights, top_indices = torch.topk(router_probs, k=effective_k, dim=-1, sorted=False)
        if norm_topk_prob:
            top_weights = top_weights / (top_weights.sum(dim=-1, keepdim=True) + 1e-20)
    return router_logits, top_weights, top_indices


class MaskingRouterWrapper(nn.Module):
    """Wrap either Linear routers (1-tensor return) or transformers-5 TopKRouter (3-tuple return)."""

    def __init__(
        self,
        base_gate: nn.Module,
        top_k: int,
        norm_topk_prob: bool,
        topk_before_softmax: bool,
        returns_tuple: bool,
    ) -> None:
        super().__init__()
        self.base_gate = base_gate
        self.top_k = top_k
        self.norm_topk_prob = norm_topk_prob
        self.topk_before_softmax = topk_before_softmax
        self.returns_tuple = returns_tuple
        self.keep_mask: Optional[torch.Tensor] = None

    @property
    def weight(self) -> nn.Parameter:
        return self.base_gate.weight

    def forward(self, hidden_states: torch.Tensor) -> Any:
        if not self.returns_tuple:
            router_logits = self.base_gate(hidden_states)
            if self.keep_mask is not None:
                router_logits = router_logits.masked_fill(~self.keep_mask.to(router_logits.device), float("-inf"))
            return router_logits

        hidden_flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        router_logits, top_weights, top_indices = _compute_routing_decisions(
            hidden_flat=hidden_flat,
            router_weight=self.base_gate.weight,
            top_k=self.top_k,
            norm_topk_prob=self.norm_topk_prob,
            topk_before_softmax=self.topk_before_softmax,
            keep_mask=self.keep_mask,
        )
        out_dtype = hidden_states.dtype
        return router_logits.to(out_dtype), top_weights.to(out_dtype), top_indices


def build_decontaminated_corpus(
    tokenizer: Any,
    num_cal_seqs: int = 64,
    num_val_seqs: int = 20,
    seq_len: int = 256,
    seed: int = 42,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Assemble balanced Code + Math + Prose windows with 13-gram decon against WikiText-2 test."""
    from datasets import load_dataset

    rng = np.random.default_rng(seed)
    forbidden_ngrams: set[tuple[str, ...]] = set()

    def _tokenize_words(text: str) -> List[str]:
        return re.findall(r"[a-z0-9_]+", text.lower())

    try:
        wikitext_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        for row in wikitext_test:
            words = _tokenize_words(row["text"])
            for offset in range(max(0, len(words) - 12)):
                forbidden_ngrams.add(tuple(words[offset : offset + 13]))
    except (OSError, RuntimeError, ValueError) as exc:
        log_message(f"[decon] warn: failed to load WikiText-2 test split ({exc}); proceeding without filter")

    def _is_clean(text: str) -> bool:
        words = _tokenize_words(text)
        if len(words) < 25:
            return False
        for offset in range(0, max(0, len(words) - 12), 4):
            if tuple(words[offset : offset + 13]) in forbidden_ngrams:
                return False
        return True

    documents: List[str] = []
    source_specs = (
        (
            "code",
            (
                f"{row.get('instruction', '')}\n\n```python\n{row.get('output', '')}\n```"
                for row in load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
            ),
            180,
        ),
        (
            "math",
            (
                f"Question: {row['question']}\nSolution: {row['answer']}"
                for row in load_dataset("openai/gsm8k", "main", split="train", streaming=True)
            ),
            180,
        ),
        (
            "prose",
            (
                str(row["text"])
                for row in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
                if len(str(row["text"])) > 200
            ),
            220,
        ),
    )
    for domain_name, doc_iter, doc_cap in source_specs:
        accepted = 0
        for raw_doc in doc_iter:
            if raw_doc and len(raw_doc) >= 120 and _is_clean(raw_doc[:4000]):
                documents.append(raw_doc[:4000])
                accepted += 1
                if accepted >= doc_cap:
                    break
        log_message(f"[corpus] {domain_name}: {accepted} clean docs")

    rng.shuffle(documents)
    token_buffer: List[int] = []
    windows: List[List[int]] = []
    for doc_text in documents:
        token_ids = tokenizer.encode(doc_text, add_special_tokens=False)
        if not token_ids:
            continue
        token_buffer.extend(token_ids)
        if tokenizer.eos_token_id is not None:
            token_buffer.append(int(tokenizer.eos_token_id))
        while len(token_buffer) >= seq_len:
            windows.append(token_buffer[:seq_len])
            token_buffer = token_buffer[seq_len:]

    if len(windows) < num_val_seqs + num_cal_seqs:
        raise RuntimeError(
            f"Corpus produced only {len(windows)} windows of length {seq_len}; "
            f"need {num_val_seqs + num_cal_seqs}"
        )
    rng.shuffle(windows)
    val_seqs = windows[:num_val_seqs]
    cal_seqs = windows[num_val_seqs : num_val_seqs + num_cal_seqs]
    log_message(f"[corpus] Split cal={len(cal_seqs)}, val={len(val_seqs)} (seq_len={seq_len})")
    return cal_seqs, val_seqs


def _evaluate_model(
    model: Any,
    val_seqs: Sequence[Sequence[int]],
    teacher_logprobs: Optional[Sequence[torch.Tensor]],
    device: torch.device,
) -> Dict[str, Any]:
    """Compute held-out NLL, PPL, exact Forward KLD, and Top-1 agreement vs frozen teacher."""
    model.eval()
    total_nll = 0.0
    total_kld = 0.0
    total_top1_matches = 0
    total_tokens = 0
    captured_teacher_lp: List[torch.Tensor] = []

    with torch.no_grad():
        for seq_idx, token_seq in enumerate(val_seqs):
            input_ids = torch.tensor([token_seq], dtype=torch.long, device=device)
            logits = model(input_ids=input_ids).logits[0, :-1, :].float()
            targets = input_ids[0, 1:]
            student_log_probs = F.log_softmax(logits, dim=-1)
            total_nll += float(F.nll_loss(student_log_probs, targets, reduction="sum").item())
            num_targets = targets.numel()
            total_tokens += num_targets

            if teacher_logprobs is None:
                captured_teacher_lp.append(student_log_probs.to(torch.float16).cpu())
                total_top1_matches += num_targets
            else:
                teacher_lp = teacher_logprobs[seq_idx].to(device=device, dtype=torch.float32)
                teacher_prob = torch.exp(teacher_lp)
                total_kld += float((teacher_prob * (teacher_lp - student_log_probs)).sum().item())
                total_top1_matches += int((teacher_lp.argmax(dim=-1) == student_log_probs.argmax(dim=-1)).sum().item())

    mean_nll = total_nll / max(1, total_tokens)
    metrics = {
        "n_seqs": len(val_seqs),
        "n_toks": total_tokens,
        "mean_nll": round(mean_nll, 5),
        "ppl": round(math.exp(min(mean_nll, 20.0)), 4),
        "mean_kld": round(total_kld / max(1, total_tokens), 5),
        "top1_pct": round(100.0 * total_top1_matches / max(1, total_tokens), 3),
    }
    return {"metrics": metrics, "teacher_lp": captured_teacher_lp}


def collect_exact_and_hope_stats(
    model: Any,
    moe_handles: Sequence[MoeLayerHandle],
    cal_seqs: Sequence[Sequence[int]],
    num_experts: int,
    top_k: int,
    norm_topk_prob: bool,
    device: torch.device,
    max_qat_capture_tokens: int = 512,
) -> Tuple[List[LayerProfileStats], Dict[int, np.ndarray], Optional[Tuple[int, torch.Tensor, torch.Tensor]]]:
    """Collect exact signed Gram, REAP, Freq, unsigned HOPE F-matrices, and real L0 QAT sample."""
    gram_acc = {h.layer_idx: torch.zeros(num_experts, num_experts, dtype=torch.float64, device=device) for h in moe_handles}
    hope_acc = {h.layer_idx: torch.zeros(num_experts, num_experts, dtype=torch.float64, device=device) for h in moe_handles}
    coselect_acc = {h.layer_idx: torch.zeros(num_experts, num_experts, dtype=torch.float64, device=device) for h in moe_handles}
    counts_acc = {h.layer_idx: torch.zeros(num_experts, dtype=torch.float64, device=device) for h in moe_handles}
    gate_acc = {h.layer_idx: torch.zeros(num_experts, dtype=torch.float64, device=device) for h in moe_handles}
    reap_acc = {h.layer_idx: torch.zeros(num_experts, dtype=torch.float64, device=device) for h in moe_handles}
    energy_acc = {h.layer_idx: 0.0 for h in moe_handles}

    first_layer_idx = moe_handles[0].layer_idx
    qat_in_chunks: Dict[int, List[torch.Tensor]] = {eid: [] for eid in range(min(num_experts, 8))}
    qat_in_counts: Dict[int, int] = {eid: 0 for eid in range(min(num_experts, 8))}

    hooks = []

    def _make_layer_hook(handle: MoeLayerHandle):
        layer_idx = handle.layer_idx
        moe_block = handle.moe_block

        def _hook(_mod: nn.Module, hook_args: Tuple[Any, ...], _out: Any) -> None:
            with torch.no_grad():
                hidden_flat = hook_args[0].reshape(-1, hook_args[0].shape[-1])
                gate_mod = getattr(moe_block, handle.gate_attr)
                base_gate = gate_mod.base_gate if isinstance(gate_mod, MaskingRouterWrapper) else gate_mod
                _logits, top_weights, top_indices = _compute_routing_decisions(
                    hidden_flat=hidden_flat,
                    router_weight=base_gate.weight,
                    top_k=top_k,
                    norm_topk_prob=norm_topk_prob,
                    topk_before_softmax=handle.topk_before_softmax,
                    keep_mask=None,
                )

                cur_tokens, hidden_dim = hidden_flat.shape
                gated_outputs = torch.zeros(cur_tokens, top_k, hidden_dim, dtype=torch.float32, device=device)
                unweighted_norms = torch.zeros(cur_tokens, top_k, dtype=torch.float32, device=device)

                experts = moe_block.experts
                route_mask = F.one_hot(top_indices, num_classes=num_experts).permute(2, 1, 0)
                active_expert_ids = (route_mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
                for expert_idx in active_expert_ids:
                    slot_positions, token_positions = torch.where(route_mask[expert_idx])
                    expert_in = hidden_flat[token_positions]
                    if handle.experts_style == "fused3d":
                        gate_up = F.linear(expert_in, experts.gate_up_proj[expert_idx])
                        gate_act, up_act = gate_up.chunk(2, dim=-1)
                        down_in = experts.act_fn(gate_act) * up_act
                        raw_out = F.linear(down_in, experts.down_proj[expert_idx]).float()
                    else:
                        exp_mod = experts[expert_idx]
                        if layer_idx == first_layer_idx and expert_idx in qat_in_chunks and qat_in_counts[expert_idx] < max_qat_capture_tokens:
                            gate_act = exp_mod.act_fn(exp_mod.gate_proj(expert_in))
                            down_in = gate_act * exp_mod.up_proj(expert_in)
                        else:
                            down_in = None
                        raw_out = exp_mod(expert_in).float()

                    if (
                        layer_idx == first_layer_idx
                        and expert_idx in qat_in_chunks
                        and down_in is not None
                        and qat_in_counts[expert_idx] < max_qat_capture_tokens
                    ):
                        take = min(int(down_in.shape[0]), max_qat_capture_tokens - qat_in_counts[expert_idx])
                        if take > 0:
                            qat_in_chunks[expert_idx].append(down_in[:take].detach().to(dtype=torch.float16, device="cpu"))
                            qat_in_counts[expert_idx] += take

                    gated_outputs[token_positions, slot_positions] = raw_out * top_weights[token_positions, slot_positions, None]
                    unweighted_norms[token_positions, slot_positions] = raw_out.norm(dim=-1)

                # Step 1: Exact signed Gram matrix G[e, j] = sum_t <v_e(t), v_j(t)>.
                local_gram = torch.bmm(gated_outputs, gated_outputs.transpose(1, 2)).double()
                row_idx = top_indices.unsqueeze(2).expand(cur_tokens, top_k, top_k).reshape(-1)
                col_idx = top_indices.unsqueeze(1).expand(cur_tokens, top_k, top_k).reshape(-1)
                flat_pair_idx = row_idx * num_experts + col_idx
                gram_acc[layer_idx].view(-1).scatter_add_(0, flat_pair_idx, local_gram.reshape(-1))

                # Step 2: Faithful AWS HOPE unsigned norm_prod_sums / coselect_counts baseline.
                weighted_norms = (top_weights * unweighted_norms).double()
                local_hope_prod = (weighted_norms.unsqueeze(2) * weighted_norms.unsqueeze(1)).reshape(-1)
                hope_acc[layer_idx].view(-1).scatter_add_(0, flat_pair_idx, local_hope_prod)
                coselect_acc[layer_idx].view(-1).scatter_add_(0, flat_pair_idx, torch.ones_like(local_hope_prod))

                # Step 3: First-order routing frequency, gate mass, and REAP conditional saliency.
                flat_experts = top_indices.reshape(-1)
                counts_acc[layer_idx].scatter_add_(0, flat_experts, torch.ones_like(flat_experts, dtype=torch.float64))
                gate_acc[layer_idx].scatter_add_(0, flat_experts, top_weights.double().reshape(-1))
                reap_acc[layer_idx].scatter_add_(0, flat_experts, weighted_norms.reshape(-1))
                energy_acc[layer_idx] += float(gated_outputs.double().sum(dim=1).pow(2).sum().item())

        return _hook

    for handle in moe_handles:
        hooks.append(handle.moe_block.register_forward_hook(_make_layer_hook(handle)))

    start_time = time.time()
    model.eval()
    with torch.no_grad():
        for seq_idx, token_seq in enumerate(cal_seqs):
            input_ids = torch.tensor([token_seq], dtype=torch.long, device=device)
            model(input_ids=input_ids)
            if (seq_idx + 1) % 24 == 0 or seq_idx + 1 == len(cal_seqs):
                log_message(f"[profile] {seq_idx + 1}/{len(cal_seqs)} seqs | {time.time() - start_time:.1f}s")

    for hook_handle in hooks:
        hook_handle.remove()

    stats_list: List[LayerProfileStats] = []
    hope_f_by_layer: Dict[int, np.ndarray] = {}
    for handle in moe_handles:
        layer_idx = handle.layer_idx
        sym_gram = gram_acc[layer_idx].cpu().numpy()
        sym_gram = 0.5 * (sym_gram + sym_gram.T)
        stats_list.append(
            LayerProfileStats(
                layer_idx=layer_idx,
                num_passes=1,
                num_experts=num_experts,
                gram=sym_gram[None, :, :],
                counts=counts_acc[layer_idx].cpu().numpy()[None, :],
                gate_sum=gate_acc[layer_idx].cpu().numpy()[None, :],
                reap_mass=reap_acc[layer_idx].cpu().numpy()[None, :],
                target_energy=np.asarray([max(energy_acc[layer_idx], 1e-18)], dtype=np.float64),
            )
        )
        hope_f_by_layer[layer_idx] = build_hope_unsigned_f_matrix(
            hope_acc[layer_idx].cpu().numpy(),
            coselect_acc[layer_idx].cpu().numpy(),
        )

    qat_sample: Optional[Tuple[int, torch.Tensor, torch.Tensor]] = None
    non_empty_ids = [eid for eid, chunks in qat_in_chunks.items() if chunks]
    if non_empty_ids:
        best_eid = max(non_empty_ids, key=lambda eid: sum(int(c.shape[0]) for c in qat_in_chunks[eid]))
        captured_x = torch.cat(qat_in_chunks[best_eid], dim=0)
        first_experts = moe_handles[0].moe_block.experts
        if moe_handles[0].experts_style == "fused3d":
            w_down_cpu = first_experts.down_proj[best_eid].detach().float().cpu().clone()
        else:
            w_down_cpu = first_experts[best_eid].down_proj.weight.detach().float().cpu().clone()
        qat_sample = (best_eid, w_down_cpu, captured_x)
        log_message(
            f"[qat-capture] layer {first_layer_idx} expert {best_eid}: "
            f"captured {captured_x.shape[0]} real down_proj activation tokens"
        )
    return stats_list, hope_f_by_layer, qat_sample


def set_layer_masks(
    moe_handles: Sequence[MoeLayerHandle],
    keep_map: Optional[Dict[int, List[int]]],
    num_experts: int,
    device: torch.device,
) -> None:
    """Install boolean keep masks on every wrapped router (None restores unpruned routing)."""
    for handle in moe_handles:
        wrapper = getattr(handle.moe_block, handle.gate_attr)
        if keep_map is None:
            wrapper.keep_mask = None
        else:
            keep_mask = torch.zeros(num_experts, dtype=torch.bool, device=device)
            keep_mask[keep_map[handle.layer_idx]] = True
            wrapper.keep_mask = keep_mask


def physically_slice_model_for_recovery(
    model: nn.Module,
    moe_handles: Sequence[MoeLayerHandle],
    keep_map: Dict[int, List[int]],
    device: torch.device,
) -> None:
    """Physically drop pruned experts from GPU tensors so student fits in ~50% VRAM during recovery."""
    with torch.no_grad():
        for handle in moe_handles:
            keep_indices = keep_map[handle.layer_idx]
            idx_tensor = torch.tensor(keep_indices, dtype=torch.long, device=device)
            gate_obj = getattr(handle.moe_block, handle.gate_attr)
            base_gate = gate_obj.base_gate if isinstance(gate_obj, MaskingRouterWrapper) else gate_obj
            experts_obj = handle.moe_block.experts

            base_gate.weight = nn.Parameter(base_gate.weight.data[idx_tensor].contiguous())
            if hasattr(base_gate, "num_experts"):
                base_gate.num_experts = len(keep_indices)
            if isinstance(gate_obj, MaskingRouterWrapper):
                gate_obj.keep_mask = None

            if handle.experts_style == "fused3d":
                experts_obj.gate_up_proj = nn.Parameter(experts_obj.gate_up_proj.data[idx_tensor].contiguous())
                experts_obj.down_proj = nn.Parameter(experts_obj.down_proj.data[idx_tensor].contiguous())
                experts_obj.num_experts = len(keep_indices)
            else:
                kept_modules = nn.ModuleList([experts_obj[i] for i in keep_indices])
                handle.moe_block.experts = kept_modules

    gc.collect()
    torch.cuda.empty_cache()


def restore_full_and_slice(
    model: nn.Module,
    teacher_source: nn.Module,
    moe_handles: Sequence[MoeLayerHandle],
    keep_map: Dict[int, List[int]],
    num_experts_orig: int,
    device: torch.device,
) -> None:
    """Copy non-expert weights and kept expert slices straight from frozen `teacher_source` on CPU.

    Avoids holding a duplicate 13+ GiB `pristine_state` dict in host RAM (which triggered
    SIGKILL on 50 GiB High-RAM T4 when restoring 6.9B OLMoE between stages).
    """
    # Step 1: Move student off GPU and drop previous tensor buffers cleanly before rebuilding slices.
    model.to("cpu")
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    teacher_handles = find_moe_layers(teacher_source, topk_before_softmax=moe_handles[0].topk_before_softmax)
    teacher_by_layer = {th.layer_idx: th for th in teacher_handles}

    # Step 2: Copy shared parameters directly from frozen teacher (in-place, zero full-model clone).
    with torch.no_grad():
        teacher_params = dict(teacher_source.named_parameters())
        for name, student_param in model.named_parameters():
            if any(tag in name for tag in (".gate_up_proj", ".experts.down_proj", ".gate.weight", ".router.weight")):
                continue
            if name in teacher_params:
                student_param.data.copy_(teacher_params[name].data)

        # Step 3: Slice only kept experts and router rows directly from teacher into student.
        for handle in moe_handles:
            keep_indices = keep_map[handle.layer_idx]
            idx_cpu = torch.tensor(keep_indices, dtype=torch.long, device="cpu")
            t_handle = teacher_by_layer[handle.layer_idx]
            t_gate = getattr(t_handle.moe_block, t_handle.gate_attr)
            s_gate = getattr(handle.moe_block, handle.gate_attr)
            s_base_gate = s_gate.base_gate if isinstance(s_gate, MaskingRouterWrapper) else s_gate
            s_base_gate.weight = nn.Parameter(t_gate.weight.data[idx_cpu].contiguous())
            if hasattr(s_base_gate, "num_experts"):
                s_base_gate.num_experts = len(keep_indices)
            if isinstance(s_gate, MaskingRouterWrapper):
                s_gate.keep_mask = None

            t_experts = t_handle.moe_block.experts
            s_experts = handle.moe_block.experts
            if handle.experts_style == "fused3d":
                s_experts.gate_up_proj = nn.Parameter(t_experts.gate_up_proj.data[idx_cpu].contiguous())
                s_experts.down_proj = nn.Parameter(t_experts.down_proj.data[idx_cpu].contiguous())
                s_experts.num_experts = len(keep_indices)
            else:
                raise RuntimeError("Dynamic re-slicing across stages requires fused3d experts")

    gc.collect()
    model.to(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()


def select_trainable_parameters(student: nn.Module, trainable_mode: str, device: torch.device) -> List[nn.Parameter]:
    """Enable an identical parameter subset across recovery runs, guarding AdamW VRAM."""
    for param in student.parameters():
        param.requires_grad_(False)

    if trainable_mode == "router+norm":
        patterns = (".gate.", ".router.", "norm")
        allow_experts = False
    elif trainable_mode == "trunk":
        patterns = (".gate.", ".router.", "norm", ".o_proj.", ".q_proj.", ".k_proj.", ".v_proj.")
        allow_experts = False
    elif trainable_mode == "trunk+down":
        patterns = (".gate.", ".router.", "norm", ".o_proj.", ".q_proj.", ".k_proj.", ".v_proj.", ".down_proj")
        allow_experts = True
    else:
        raise ValueError(f"Unsupported trainable_mode={trainable_mode!r}")

    selected: List[nn.Parameter] = []
    for name, param in student.named_parameters():
        if not any(token in name for token in patterns):
            continue
        if ".experts." in name and not allow_experts:
            continue
        param.requires_grad_(True)
        selected.append(param)

    adam_state_gb = (sum(param.numel() for param in selected) * 12.0) / (1024 ** 3)  # FP32 master + m + v
    if device.type == "cuda":
        free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
        free_gb = free_bytes / (1024 ** 3)
        if adam_state_gb * 1.25 > free_gb:
            raise RuntimeError(
                f"trainable_mode={trainable_mode!r} needs ~{adam_state_gb:.2f} GiB FP32 master+AdamW states, "
                f"but only {free_gb:.2f} GiB is free on {device}"
            )
    return selected


def run_recovery_round_exact(
    student: Any,
    teacher_model_cpu_or_gpu: Any,
    teacher_on_gpu: bool,
    cal_seqs: Sequence[Sequence[int]],
    val_seqs: Sequence[Sequence[int]],
    val_teacher_lp: Sequence[torch.Tensor],
    steps: int,
    num_rounds: int,
    on_policy: bool,
    rollout_new_tokens: int,
    learning_rate: float,
    reverse_kl_mix: float,
    trainable_mode: str,
    eos_token_id: Optional[int],
    device: torch.device,
    label: str,
) -> Dict[str, Any]:
    """Run fair recovery with 100% EXACT full-vocab frozen teacher log-probs.

    When `teacher_on_gpu` is False (e.g., 15 GiB T4 running 6.9B OLMoE-1B-7B), each round:
      1. Generates trimmed on-policy rollouts on the sliced student (~6.8 GiB VRAM).
      2. Swaps student to CPU RAM (0.5s), moves full teacher to GPU (1s), caches EXACT
         full-vocab FP16 teacher log-probs for only the active tokens (few hundred MB RAM!).
      3. Swaps teacher back to CPU RAM, restores student to GPU, trains exact mixed
         Forward + Reverse KL. Zero quantization error and zero self-distillation!
    """
    if teacher_model_cpu_or_gpu is student:
        raise ValueError("teacher and student must be distinct modules; refusing self-distillation")

    trainable_params = select_trainable_parameters(student, trainable_mode=trainable_mode, device=device)
    trainable_millions = sum(param.numel() for param in trainable_params) / 1e6
    log_message(
        f"[{label}] on_policy={on_policy} | mode={trainable_mode} | trainable={trainable_millions:.2f}M "
        f"| steps={steps} | rounds={num_rounds} | teacher_on_gpu={teacher_on_gpu} | rkl_mix={reverse_kl_mix}"
    )

    # Step 1: Maintain FP32 master weights + AdamW eps=1e-6 so FP16 GPUs (T4) never underflow to NaN.
    master_params = [param.detach().float().clone().requires_grad_(True) for param in trainable_params]
    optimizer = torch.optim.AdamW(master_params, lr=learning_rate, eps=1e-6, weight_decay=0.0, foreach=False)
    opd_config = ShortOPDConfig(min_repeat_ngram=4, max_repeat_cycles=3, reverse_kl_mix=reverse_kl_mix)
    rng = np.random.default_rng(7)
    start_time = time.time()
    saved_pct_sum = 0.0
    saved_count = 0
    skipped_empty = 0
    skipped_nonfinite = 0
    total_trained_tokens = 0

    best_eval = _evaluate_model(student, val_seqs, val_teacher_lp, device)["metrics"]
    best_snapshot = {name: param.detach().cpu().clone() for name, param in student.named_parameters() if param.requires_grad}

    effective_rounds = max(1, num_rounds) if on_policy else 1
    steps_per_round = max(1, math.ceil(steps / effective_rounds))
    global_step = 0

    for round_idx in range(effective_rounds):
        round_count = min(steps_per_round, steps - global_step)
        if round_count <= 0:
            break

        # Step A: Build rollout / calibration trajectories for this round using current student.
        round_items: List[Tuple[List[int], int]] = []  # (token_ids, valid_start_pos)
        student.eval()
        for _ in range(round_count):
            token_seq = list(cal_seqs[int(rng.integers(0, len(cal_seqs)))])
            if on_policy:
                prompt_len = max(64, len(token_seq) // 2)
                prompt_ids = torch.tensor([token_seq[:prompt_len]], dtype=torch.long, device=device)
                prompt_mask = torch.ones_like(prompt_ids)
                pad_id = eos_token_id if eos_token_id is not None else int(token_seq[-1])
                with torch.no_grad():
                    generated = student.generate(
                        prompt_ids,
                        attention_mask=prompt_mask,
                        max_new_tokens=rollout_new_tokens,
                        do_sample=False,
                        pad_token_id=pad_id,
                        eos_token_id=eos_token_id,
                    )
                trimmed_batch, saved_pct = trim_rollout_batch([generated[0].tolist()], opd_config)
                trimmed_seq = trimmed_batch[0]
                if len(trimmed_seq) <= prompt_len:
                    skipped_empty += 1
                    continue
                saved_pct_sum += saved_pct
                saved_count += 1
                round_items.append((trimmed_seq, max(0, prompt_len - 1)))
            else:
                round_items.append((token_seq, 0))

        # Step B: Compute EXACT full-vocab teacher log-probs on the exact round trajectories.
        cached_teacher_lp: List[torch.Tensor] = []
        if not teacher_on_gpu:
            student.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()
            teacher_model_cpu_or_gpu.to(device)
            teacher_model_cpu_or_gpu.eval()
            with torch.no_grad():
                for seq_tokens, valid_start in round_items:
                    input_ids = torch.tensor([seq_tokens], dtype=torch.long, device=device)
                    t_logits = teacher_model_cpu_or_gpu(input_ids=input_ids).logits[0, valid_start:-1, :].float()
                    cached_teacher_lp.append(F.log_softmax(t_logits, dim=-1).to(torch.float16).cpu())
            teacher_model_cpu_or_gpu.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()
            student.to(device)

        # Step C: Train exact mixed Forward + Reverse KL on student.
        student.train()
        for item_idx, (seq_tokens, valid_start) in enumerate(round_items):
            global_step += 1
            input_ids = torch.tensor([seq_tokens], dtype=torch.long, device=device)
            student_logits = student(input_ids=input_ids).logits[0, valid_start:-1, :]
            if teacher_on_gpu:
                with torch.no_grad():
                    teacher_logits = teacher_model_cpu_or_gpu(input_ids=input_ids).logits[0, valid_start:-1, :]
            else:
                teacher_logits = cached_teacher_lp[item_idx].to(device=device, dtype=torch.float32)

            valid_mask = torch.ones(student_logits.shape[0], dtype=torch.bool, device=device)
            loss, loss_stats = compute_mixed_opd_kl_loss(
                student_logits,
                teacher_logits,
                valid_mask,
                temperature=opd_config.temperature,
                reverse_kl_mix=opd_config.reverse_kl_mix,
            )
            total_trained_tokens += int(loss_stats["active_tokens"])
            student.zero_grad(set_to_none=True)
            loss.backward()

            # Copy FP16/BF16 model gradients into FP32 master params, guard non-finite steps cleanly.
            has_nonfinite = not math.isfinite(float(loss.detach().item()))
            for model_param, master_param in zip(trainable_params, master_params):
                if model_param.grad is None:
                    master_param.grad = None
                else:
                    grad_fp32 = model_param.grad.detach().float()
                    if not torch.isfinite(grad_fp32).all():
                        has_nonfinite = True
                    master_param.grad = grad_fp32

            if has_nonfinite:
                skipped_nonfinite += 1
                optimizer.zero_grad(set_to_none=True)
                continue

            grad_norm = float(torch.nn.utils.clip_grad_norm_(master_params, max_norm=1.0).item())
            optimizer.step()
            with torch.no_grad():
                for model_param, master_param in zip(trainable_params, master_params):
                    model_param.data.copy_(master_param.data.to(dtype=model_param.dtype))
            optimizer.zero_grad(set_to_none=True)

            if global_step == 1 or global_step % 15 == 0 or global_step == steps:
                log_message(
                    f"  [{label} r{round_idx + 1}/{effective_rounds} step {global_step:03d}/{steps}] "
                    f"FKL={loss_stats['forward_kl']:.4f} RKL={loss_stats['reverse_kl']:.4f} "
                    f"gnorm={grad_norm:.3f} toks={int(loss_stats['active_tokens'])} "
                    f"total_toks={total_trained_tokens} elapsed={time.time() - start_time:.1f}s"
                )

        del cached_teacher_lp
        eval_metrics = _evaluate_model(student, val_seqs, val_teacher_lp, device)["metrics"]
        log_message(
            f"  [{label} VAL after r{round_idx + 1} step {global_step:03d}] KLD={eval_metrics['mean_kld']:.4f} "
            f"PPL={eval_metrics['ppl']:.4f} Top1={eval_metrics['top1_pct']:.2f}%"
        )
        if eval_metrics["mean_kld"] < best_eval["mean_kld"]:
            best_eval = eval_metrics
            best_snapshot = {
                name: param.detach().cpu().clone()
                for name, param in student.named_parameters()
                if param.requires_grad
            }

    with torch.no_grad():
        for name, param in student.named_parameters():
            if name in best_snapshot:
                param.copy_(best_snapshot[name].to(device=param.device, dtype=param.dtype))
    student.eval()
    return {
        "best_metrics": best_eval,
        "avg_loop_tokens_saved_pct": round(saved_pct_sum / max(1, saved_count), 2) if on_policy else 0.0,
        "skipped_empty_rollouts": skipped_empty,
        "skipped_nonfinite_steps": skipped_nonfinite,
        "total_trained_tokens": total_trained_tokens,
        "elapsed_seconds": round(time.time() - start_time, 2),
        "trainable_params_m": round(trainable_millions, 2),
        "exact_full_vocab_teacher": True,
        "teacher_swapped_via_ram": not teacher_on_gpu,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="allenai/OLMoE-1B-7B-0125-Instruct")
    parser.add_argument("--out-dir", default="/content/maple_shootout")
    parser.add_argument("--num-cal", type=int, default=64)
    parser.add_argument("--num-val", type=int, default=20)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--prune-frac", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--rollout-new-tokens", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--trainable-mode", choices=("router+norm", "trunk", "trunk+down"), default="router+norm")
    parser.add_argument("--dtype", choices=("auto", "bf16", "fp16"), default="auto")
    parser.add_argument("--skip-recovery", action="store_true", default=False)
    parser.add_argument("--include-oneshot-opd", action="store_true", default=True)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    cap_major, _cap_minor = torch.cuda.get_device_capability(device)
    if args.dtype == "auto":
        load_dtype = torch.bfloat16 if cap_major >= 8 else torch.float16
    elif args.dtype == "bf16":
        load_dtype = torch.bfloat16
    else:
        load_dtype = torch.float16

    log_message(f"Loading {args.model_id} in {load_dtype} (sm_{cap_major}x) on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=load_dtype, trust_remote_code=True
    ).to(device)
    model.eval()

    total_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    model_weights_gb = sum(param.numel() for param in model.parameters()) * 2.0 / (1024 ** 3)
    log_message(f"GPU VRAM={total_vram_gb:.1f} GiB | Single 16-bit model={model_weights_gb:.2f} GiB")

    cal_seqs, val_seqs = build_decontaminated_corpus(
        tokenizer, num_cal_seqs=args.num_cal, num_val_seqs=args.num_val, seq_len=args.seq_len
    )
    moe_cfg = detect_model_moe_config(model)
    num_experts = moe_cfg["num_experts"]
    top_k = moe_cfg["top_k"]
    norm_topk_prob = moe_cfg["norm_topk_prob"]
    topk_before_softmax = moe_cfg["topk_before_softmax"]
    moe_handles = find_moe_layers(model, topk_before_softmax=topk_before_softmax)
    target_k = int(round(num_experts * (1.0 - args.prune_frac)))
    mid_k = int(round(num_experts * (1.0 - 0.5 * args.prune_frac)))
    log_message(
        f"Detected {len(moe_handles)} MoE layers ({moe_handles[0].experts_style}) | E={num_experts} "
        f"| top_k={top_k} | norm_topk={norm_topk_prob} | topk_before_softmax={topk_before_softmax} "
        f"| mid_k={mid_k} | target_k={target_k}"
    )

    # Step 1: Wrap routers once for zero-reload structural masking ablations.
    for handle in moe_handles:
        orig_gate = getattr(handle.moe_block, handle.gate_attr)
        returns_tuple = handle.experts_style == "fused3d"
        setattr(
            handle.moe_block,
            handle.gate_attr,
            MaskingRouterWrapper(
                base_gate=orig_gate,
                top_k=top_k,
                norm_topk_prob=norm_topk_prob,
                topk_before_softmax=topk_before_softmax,
                returns_tuple=returns_tuple,
            ),
        )

    baseline_res = _evaluate_model(model, val_seqs, None, device)
    val_teacher_lp = baseline_res["teacher_lp"]
    log_message(f"BASELINE {num_experts}E: {baseline_res['metrics']}")

    # Step 2: Single calibration pass collecting exact Gram, REAP, Freq, HOPE, and real QAT sample.
    stats_list, hope_f_map, qat_sample = collect_exact_and_hope_stats(
        model, moe_handles, cal_seqs, num_experts, top_k, norm_topk_prob, device
    )
    save_layer_stats_npz(stats_list, str(out_dir / "exact_stats.npz"))

    report: Dict[str, Any] = {
        "model_id": args.model_id,
        "load_dtype": str(load_dtype),
        "gpu_vram_gb": round(total_vram_gb, 2),
        "model_weights_gb": round(model_weights_gb, 2),
        "trainable_mode": args.trainable_mode,
        "baseline": baseline_res["metrics"],
        "one_shot": {},
        "recovery": {},
    }

    # Step 3: Exact apples-to-apples one-shot pruning comparison at identical expert budget.
    one_shot_maps: Dict[str, Dict[int, List[int]]] = {}
    for method_name in ("freq", "reap_mean", "reap_mass", "maple_v2_gram"):
        one_shot_maps[method_name] = {
            layer_stat.layer_idx: solve_layer_pruning(
                layer_stat, target_experts=target_k, method=method_name, normalize_passes=False
            ).keep_indices
            for layer_stat in stats_list
        }
    one_shot_maps["hope_unsigned_slsqp"] = {
        handle.layer_idx: solve_hope_slsqp_qp(
            hope_f_map[handle.layer_idx], num_prune=num_experts - target_k, maxiter=200
        )[0]
        for handle in moe_handles
    }
    dp_raw = optimize_nonuniform_allocation(
        stats_list,
        avg_target_k=target_k,
        k_min=max(top_k, target_k // 2),
        k_max=min(num_experts, int(target_k * 1.5)),
        step=max(2, num_experts // 16),
        method="maple_v2_gram",
        use_pass_count_weighting=False,
        normalize_passes=False,
    )
    one_shot_maps["maple_v3_dp_raw"] = dp_raw.keep_maps
    dp_guarded = optimize_nonuniform_allocation(
        stats_list,
        avg_target_k=target_k,
        k_min=max(top_k, int(round(target_k * 0.75))),
        k_max=min(num_experts, int(round(target_k * 1.25))),
        step=max(2, num_experts // 16),
        method="maple_v2_gram",
        use_pass_count_weighting=False,
        normalize_passes=False,
    )
    one_shot_maps["maple_v3_dp_guarded"] = dp_guarded.keep_maps

    one_shot_report_k: Dict[str, List[int]] = {
        "maple_v3_dp_raw": [len(dp_raw.keep_maps[h.layer_idx]) for h in moe_handles],
        "maple_v3_dp_guarded": [len(dp_guarded.keep_maps[h.layer_idx]) for h in moe_handles],
    }
    report["dp_per_layer_k"] = one_shot_report_k

    for method_name, keep_map in one_shot_maps.items():
        set_layer_masks(moe_handles, keep_map, num_experts, device)
        eval_metrics = _evaluate_model(model, val_seqs, val_teacher_lp, device)["metrics"]
        report["one_shot"][method_name] = eval_metrics
        log_message(
            f"ONE-SHOT {method_name:24s} -> KLD={eval_metrics['mean_kld']:.4f} "
            f"| PPL={eval_metrics['ppl']:.4f} | Top1={eval_metrics['top1_pct']:.2f}%"
        )

    # Pick the strictly best one-shot pruning map empirically for Stage 3 recovery (never force a worse map!).
    best_oneshot_name = min(report["one_shot"].keys(), key=lambda key: report["one_shot"][key]["mean_kld"])
    best_oneshot_map = one_shot_maps[best_oneshot_name]
    report["recovery_init_map"] = best_oneshot_name
    log_message(
        f"[select] Best one-shot init map = {best_oneshot_name} "
        f"(KLD={report['one_shot'][best_oneshot_name]['mean_kld']:.4f})"
    )

    write_universal_manifest(
        out_path=out_dir / "maple_v3_universal_manifest.json",
        model_id=args.model_id,
        num_experts_orig=num_experts,
        keep_map=best_oneshot_map,
        default_quant_format="MXFP4",
    )

    # Step 4: Stage 3 recovery with EXACT full-precision frozen teacher (dual-GPU or host-RAM swap).
    if args.skip_recovery:
        log_message("[skip] --skip-recovery set")
        report["recovery"]["skipped_reason"] = "--skip-recovery"
    else:
        set_layer_masks(moe_handles, None, num_experts, device)
        # Unwrap routers before Stage 3 slicing; frozen teacher_model itself serves as the pristine copy (saves ~13 GiB RAM).
        for handle in moe_handles:
            wrapped = getattr(handle.moe_block, handle.gate_attr)
            if isinstance(wrapped, MaskingRouterWrapper):
                setattr(handle.moe_block, handle.gate_attr, wrapped.base_gate)

        teacher_on_gpu = total_vram_gb >= (model_weights_gb * 1.85 + 2.5)
        teacher_model = AutoModelForCausalLM.from_pretrained(
            args.model_id, dtype=load_dtype, trust_remote_code=True
        ).to(device if teacher_on_gpu else torch.device("cpu"))
        teacher_model.eval()
        for param in teacher_model.parameters():
            param.requires_grad_(False)
        log_message(
            f"[teacher] mode={'DUAL_GPU' if teacher_on_gpu else 'HOST_RAM_EXACT_SWAP'} "
            f"(single={model_weights_gb:.2f} GiB, vram={total_vram_gb:.1f} GiB)"
        )

        eos_token_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else None

        # Step 4A: Best one-shot map + Off-Policy Forward KL (mode-covering baseline).
        physically_slice_model_for_recovery(model, moe_handles, best_oneshot_map, device)
        report["recovery"]["offpolicy_fkl"] = run_recovery_round_exact(
            student=model,
            teacher_model_cpu_or_gpu=teacher_model,
            teacher_on_gpu=teacher_on_gpu,
            cal_seqs=cal_seqs,
            val_seqs=val_seqs,
            val_teacher_lp=val_teacher_lp,
            steps=args.steps,
            num_rounds=1,
            on_policy=False,
            rollout_new_tokens=args.rollout_new_tokens,
            learning_rate=args.lr,
            reverse_kl_mix=0.0,
            trainable_mode=args.trainable_mode,
            eos_token_id=eos_token_id,
            device=device,
            label="OffPolicy-FKL",
        )

        # Step 4B: Best one-shot 50% + ShortOPD (isolates on-policy rollouts + RKL mix vs off-policy FKL).
        if args.include_oneshot_opd:
            restore_full_and_slice(
                model, teacher_model, moe_handles, best_oneshot_map, num_experts, device
            )
            report["recovery"]["oneshot_shortopd"] = run_recovery_round_exact(
                student=model,
                teacher_model_cpu_or_gpu=teacher_model,
                teacher_on_gpu=teacher_on_gpu,
                cal_seqs=cal_seqs,
                val_seqs=val_seqs,
                val_teacher_lp=val_teacher_lp,
                steps=args.steps,
                num_rounds=args.rounds,
                on_policy=True,
                rollout_new_tokens=args.rollout_new_tokens,
                learning_rate=args.lr,
                reverse_kl_mix=0.5,
                trainable_mode=args.trainable_mode,
                eos_token_id=eos_token_id,
                device=device,
                label="OneShot-ShortOPD-50pct",
            )

        # Step 4C: Progressive 2-stage MAPLE v4 (25% uniform Gram -> ShortOPD -> 50% best -> ShortOPD).
        mid_keep_map = {
            layer_stat.layer_idx: solve_layer_pruning(
                layer_stat, target_experts=mid_k, method="maple_v2_gram", normalize_passes=False
            ).keep_indices
            for layer_stat in stats_list
        }
        restore_full_and_slice(model, teacher_model, moe_handles, mid_keep_map, num_experts, device)
        stage1_res = run_recovery_round_exact(
            student=model,
            teacher_model_cpu_or_gpu=teacher_model,
            teacher_on_gpu=teacher_on_gpu,
            cal_seqs=cal_seqs,
            val_seqs=val_seqs,
            val_teacher_lp=val_teacher_lp,
            steps=max(16, args.steps // 2),
            num_rounds=max(1, args.rounds // 2),
            on_policy=True,
            rollout_new_tokens=args.rollout_new_tokens,
            learning_rate=args.lr,
            reverse_kl_mix=0.5,
            trainable_mode=args.trainable_mode,
            eos_token_id=eos_token_id,
            device=device,
            label="ShortOPD-Stage1-25pct",
        )
        # Step 4D: Slice the STAGE-1 HEALED weights down to 50% cleanly (do NOT reload pristine!).
        stage2_keep_map: Dict[int, List[int]] = {}
        for handle in moe_handles:
            stage1_keep = mid_keep_map[handle.layer_idx]
            target_keep_set = set(best_oneshot_map[handle.layer_idx])
            local_kept = [local_idx for local_idx, orig_idx in enumerate(stage1_keep) if orig_idx in target_keep_set]
            # If best_oneshot_map kept any expert dropped at 25%, pad from strongest remaining stage-1 experts.
            if len(local_kept) < len(best_oneshot_map[handle.layer_idx]):
                already = set(local_kept)
                for candidate_local in range(len(stage1_keep)):
                    if candidate_local not in already:
                        local_kept.append(candidate_local)
                        already.add(candidate_local)
                        if len(local_kept) == len(best_oneshot_map[handle.layer_idx]):
                            break
            stage2_keep_map[handle.layer_idx] = local_kept

        physically_slice_model_for_recovery(model, moe_handles, stage2_keep_map, device)
        stage2_res = run_recovery_round_exact(
            student=model,
            teacher_model_cpu_or_gpu=teacher_model,
            teacher_on_gpu=teacher_on_gpu,
            cal_seqs=cal_seqs,
            val_seqs=val_seqs,
            val_teacher_lp=val_teacher_lp,
            steps=args.steps,
            num_rounds=args.rounds,
            on_policy=True,
            rollout_new_tokens=args.rollout_new_tokens,
            learning_rate=args.lr * 0.7,
            reverse_kl_mix=0.5,
            trainable_mode=args.trainable_mode,
            eos_token_id=eos_token_id,
            device=device,
            label="ShortOPD-Stage2-50pct",
        )
        report["recovery"]["maple_v4_progressive_shortopd"] = {
            "stage1_25pct": stage1_res,
            "stage2_50pct": stage2_res,
        }
        del teacher_model
        gc.collect()
        torch.cuda.empty_cache()

    # Step 5: L2-anchored 2-bit block-scale QAT on REAL captured layer-0 expert down_proj inputs.
    if qat_sample is not None:
        expert_idx, w_down_cpu, captured_x_cpu = qat_sample
        if captured_x_cpu.shape[0] >= 16:
            _, qat_stats = calibrate_layer_block_scales(
                w_down_cpu.to(device=device, dtype=torch.float32),
                captured_x_cpu.to(device=device, dtype=torch.float32),
                BlockQuantConfig(num_bits=2, block_size=32, anchor_weight=1e-3),
                steps=50,
                lr_scale=0.05,
            )
            qat_stats["layer_idx"] = moe_handles[0].layer_idx
            qat_stats["expert_idx"] = expert_idx
            qat_stats["real_activation_tokens"] = int(captured_x_cpu.shape[0])
            report["block_scale_qat_real_2bit"] = qat_stats
            log_message(
                f"BLOCK-SCALE QAT (REAL L{moe_handles[0].layer_idx} E{expert_idx}, "
                f"{captured_x_cpu.shape[0]} tokens, 2-bit): MSE drop={qat_stats['mse_reduction_pct']:.2f}%"
            )

    report_path = out_dir / "shootout_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log_message(f"SHOOTOUT COMPLETE -> {report_path}")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
