"""Real-GPU Head-to-Head Shootout: Unpruned vs REAP vs awslabs/HOPE vs MAPLE v2/v3 vs ShortOPD + QAT.

Runs cleanly on Hugging Face MoE checkpoints with per-expert ModuleList weights
(default: `allenai/OLMoE-1B-7B-0125-Instruct` for rapid A100/L4 validation,
or `Qwen/Qwen3-30B-A3B` on A100-80GB / G4-96GB):
  1. Stage 0: Load full BF16 model and build 13-gram-decontaminated multi-domain
     cal/val split (code, math, prose). Measure unpruned baseline PPL / KLD / Top-1.
  2. Stage 1: Single forward pass collecting exact per-layer statistics:
     - Routing frequency (`freq`)
     - Standard `REAP` conditional mean and mass (`reap_mean`, `reap_mass`)
     - Faithful `awslabs/HOPE` unsigned `norm_prod_sums / coselect_counts` (`hope_slsqp`)
     - Exact signed total-token output Gram matrix `G[e, j] = sum_t <v_e(t), v_j(t)>`
     - Real layer-0 expert `down_proj` input activations for QAT benchmarking
  3. Stage 2: Zero-reload apples-to-apples pruning comparison at exact target expert count:
     - `freq`, `reap_mean`, `reap_mass`, `hope_unsigned_slsqp`, `maple_v2_gram`,
       and `maple_v3_dp_nonuniform` (exact DP cross-layer budget allocation).
  4. Stage 3: Fair recovery shootout at identical trainable parameter set:
     - `maple_v3_offpolicy_fkl`: One-shot 50% + off-policy Forward-KL (cached teacher
       top-K logits when teacher does not fit on GPU, never self-distilling!).
     - `maple_v3_oneshot_shortopd`: One-shot 50% + ShortOPD on-policy rollouts.
     - `maple_v4_progressive_shortopd`: Progressive 2-stage (25% -> ShortOPD -> 50% -> ShortOPD).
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


def log_message(message: str) -> None:
    """Emit timestamped UTC progress line with immediate flush for detached Colab logs."""
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC] {message}", flush=True)


def detect_model_moe_config(model: Any) -> Dict[str, Any]:
    """Read MoE expert count, routing top-k, and normalization flag across HF architectures."""
    config = model.config
    num_experts_raw = getattr(config, "num_experts", None)
    if num_experts_raw is None:
        num_experts_raw = getattr(config, "n_routed_experts", None)
    if num_experts_raw is None:
        raise ValueError("Model config exposes neither `num_experts` nor `n_routed_experts`")

    top_k_raw = getattr(config, "num_experts_per_tok", None)
    if top_k_raw is None:
        top_k_raw = getattr(config, "num_selected_experts", None)
    if top_k_raw is None:
        raise ValueError("Model config exposes neither `num_experts_per_tok` nor `num_selected_experts`")

    # Step 1: Detect whether top-k routing probabilities are renormalized after top-k selection.
    if hasattr(config, "norm_topk_prob"):
        norm_topk_prob = bool(getattr(config, "norm_topk_prob"))
    else:
        model_type = str(getattr(config, "model_type", "")).lower()
        norm_topk_prob = "olmoe" not in model_type
        log_message(
            f"[config] `norm_topk_prob` absent for model_type={model_type!r}; defaulting to {norm_topk_prob}"
        )

    return {
        "num_experts": int(num_experts_raw),
        "top_k": int(top_k_raw),
        "norm_topk_prob": norm_topk_prob,
    }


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

    # Step 1: Index all 13-word grams from WikiText-2 test split to prevent calibration leakage.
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

    # Step 2: Gather balanced documents across code, math, and prose domains.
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

    # Step 3: Pack tokenized documents into fixed-length windows and split cal/val cleanly.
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


def find_moe_layers(model: Any) -> List[Tuple[int, nn.Module, nn.Module]]:
    """Locate transformer MoE layers exposing indexable `.mlp.experts` and `.mlp.gate.weight`."""
    found: List[Tuple[int, nn.Module, nn.Module]] = []
    transformer_body = getattr(model, "model", model)
    layers = getattr(transformer_body, "layers", None)
    if layers is None:
        raise RuntimeError("Could not locate transformer `.layers` attribute on model")

    for layer_idx, layer in enumerate(layers):
        mlp_block = getattr(layer, "mlp", None)
        if mlp_block is None:
            continue
        gate_module = getattr(mlp_block, "gate", None)
        experts_module = getattr(mlp_block, "experts", None)
        if gate_module is None or experts_module is None or not hasattr(gate_module, "weight"):
            continue
        if not isinstance(experts_module, nn.ModuleList):
            raise RuntimeError(
                f"Layer {layer_idx} uses {type(experts_module).__name__} instead of nn.ModuleList; "
                "fused 3D expert tensors require a dedicated forward hook adapter"
            )
        found.append((layer_idx, mlp_block, gate_module))

    if not found:
        raise RuntimeError("No MoE layers with `.mlp.gate` and `.mlp.experts` found")
    return found


class MaskingRouterWrapper(nn.Module):
    """Wrap an MoE router Linear so masked experts receive -inf BEFORE top-k selection."""

    def __init__(self, base_gate: nn.Linear) -> None:
        super().__init__()
        self.base_gate = base_gate
        self.keep_mask: Optional[torch.Tensor] = None

    @property
    def weight(self) -> nn.Parameter:
        return self.base_gate.weight

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Exact formula: pruned logits = -inf before top-k so routing probability renormalizes over survivors.
        router_logits = self.base_gate(hidden_states)
        if self.keep_mask is not None:
            router_logits = router_logits.masked_fill(~self.keep_mask.to(router_logits.device), float("-inf"))
        return router_logits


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


def cache_teacher_topk_logits(
    teacher_model: Any,
    cal_seqs: Sequence[Sequence[int]],
    device: torch.device,
    topk: int = 256,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Cache frozen teacher top-K log-probabilities and indices on CPU for low-VRAM Off-Policy FKL."""
    teacher_model.eval()
    cached: List[Tuple[torch.Tensor, torch.Tensor]] = []
    start_time = time.time()
    with torch.no_grad():
        for seq_idx, token_seq in enumerate(cal_seqs):
            input_ids = torch.tensor([token_seq], dtype=torch.long, device=device)
            logits = teacher_model(input_ids=input_ids).logits[0, :-1, :].float()
            log_probs = F.log_softmax(logits, dim=-1)
            effective_k = min(topk, log_probs.shape[-1])
            topk_lp, topk_idx = torch.topk(log_probs, k=effective_k, dim=-1, sorted=False)
            cached.append((topk_idx.to(torch.int32).cpu(), topk_lp.to(torch.float16).cpu()))
            if (seq_idx + 1) % 32 == 0 or seq_idx + 1 == len(cal_seqs):
                log_message(f"[teacher-cache] {seq_idx + 1}/{len(cal_seqs)} seqs (top-{effective_k}) | {time.time() - start_time:.1f}s")
    return cached


def compute_cached_topk_fkl_loss(
    student_logits: torch.Tensor,
    teacher_topk_idx: torch.Tensor,
    teacher_topk_logprobs: torch.Tensor,
    temperature: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute Forward-KL against renormalized frozen teacher top-K probabilities on CPU-cached logits.

    Exact formula (over teacher top-K support S_t):
      p_tilde(v) = softmax(teacher_topk_logprobs[t] / T)
      log q(v)   = log_softmax(student_logits[t] / T)
      FKL_topk   = mean_t sum_{v in S_t} p_tilde(v) * (log p_tilde(v) - log q(v))
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    idx_long = teacher_topk_idx.to(device=student_logits.device, dtype=torch.long)
    t_lp_scaled = teacher_topk_logprobs.to(device=student_logits.device, dtype=torch.float32) / temperature
    t_lp_norm = F.log_softmax(t_lp_scaled, dim=-1)
    t_prob = torch.exp(t_lp_norm)

    s_log_probs = F.log_softmax(student_logits.float() / temperature, dim=-1)
    s_lp_gathered = torch.gather(s_log_probs, dim=-1, index=idx_long)
    fkl_per_token = (t_prob * (t_lp_norm - s_lp_gathered)).sum(dim=-1)
    mean_fkl = fkl_per_token.mean() * (temperature ** 2)
    return mean_fkl, {
        "forward_kl": float(mean_fkl.detach().item()),
        "reverse_kl": 0.0,
        "active_tokens": float(student_logits.shape[0]),
    }


def collect_exact_and_hope_stats(
    model: Any,
    moe_layers: Sequence[Tuple[int, nn.Module, nn.Module]],
    cal_seqs: Sequence[Sequence[int]],
    num_experts: int,
    top_k: int,
    norm_topk_prob: bool,
    device: torch.device,
    max_qat_capture_tokens: int = 512,
) -> Tuple[List[LayerProfileStats], Dict[int, np.ndarray], Dict[int, torch.Tensor]]:
    """Collect exact signed output Gram, REAP, Freq, unsigned HOPE F-matrices, and layer-0 QAT inputs."""
    gram_acc = {li: torch.zeros(num_experts, num_experts, dtype=torch.float64, device=device) for li, _, _ in moe_layers}
    hope_acc = {li: torch.zeros(num_experts, num_experts, dtype=torch.float64, device=device) for li, _, _ in moe_layers}
    coselect_acc = {li: torch.zeros(num_experts, num_experts, dtype=torch.float64, device=device) for li, _, _ in moe_layers}
    counts_acc = {li: torch.zeros(num_experts, dtype=torch.float64, device=device) for li, _, _ in moe_layers}
    gate_acc = {li: torch.zeros(num_experts, dtype=torch.float64, device=device) for li, _, _ in moe_layers}
    reap_acc = {li: torch.zeros(num_experts, dtype=torch.float64, device=device) for li, _, _ in moe_layers}
    energy_acc = {li: 0.0 for li, _, _ in moe_layers}

    first_layer_idx = moe_layers[0][0]
    first_layer_experts = moe_layers[0][1].experts
    captured_down_inputs: Dict[int, List[torch.Tensor]] = {eid: [] for eid in range(min(num_experts, 8))}
    captured_down_counts: Dict[int, int] = {eid: 0 for eid in range(min(num_experts, 8))}
    qat_hooks = []

    def _make_down_capture_hook(expert_idx: int):
        def _pre_hook(_mod: nn.Module, hook_args: Tuple[Any, ...]) -> None:
            if captured_down_counts[expert_idx] >= max_qat_capture_tokens:
                return
            hidden_in = hook_args[0].detach().reshape(-1, hook_args[0].shape[-1])
            remaining = max_qat_capture_tokens - captured_down_counts[expert_idx]
            slice_tensor = hidden_in[:remaining].to(dtype=torch.float16, device="cpu")
            if slice_tensor.shape[0] > 0:
                captured_down_inputs[expert_idx].append(slice_tensor)
                captured_down_counts[expert_idx] += int(slice_tensor.shape[0])

        return _pre_hook

    for expert_idx in range(min(num_experts, 8)):
        expert_mod = first_layer_experts[expert_idx]
        if hasattr(expert_mod, "down_proj"):
            qat_hooks.append(expert_mod.down_proj.register_forward_pre_hook(_make_down_capture_hook(expert_idx)))

    hooks = []

    def _make_layer_hook(layer_idx: int, mlp_block: nn.Module):
        def _hook(_mod: nn.Module, hook_args: Tuple[Any, ...], _out: Any) -> None:
            with torch.no_grad():
                hidden_flat = hook_args[0].reshape(-1, hook_args[0].shape[-1])
                base_gate = mlp_block.gate.base_gate if isinstance(mlp_block.gate, MaskingRouterWrapper) else mlp_block.gate
                router_logits = F.linear(hidden_flat.float(), base_gate.weight.float())
                router_probs = torch.softmax(router_logits, dim=-1)
                top_weights, top_indices = torch.topk(router_probs, k=top_k, dim=-1, sorted=False)
                if norm_topk_prob:
                    top_weights = top_weights / (top_weights.sum(dim=-1, keepdim=True) + 1e-20)

                cur_tokens, hidden_dim = hidden_flat.shape
                gated_outputs = torch.zeros(cur_tokens, top_k, hidden_dim, dtype=torch.float32, device=device)
                unweighted_norms = torch.zeros(cur_tokens, top_k, dtype=torch.float32, device=device)

                experts = mlp_block.experts
                route_mask = F.one_hot(top_indices, num_classes=num_experts).permute(2, 1, 0)
                active_expert_ids = (route_mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
                for expert_idx in active_expert_ids:
                    slot_positions, token_positions = torch.where(route_mask[expert_idx])
                    raw_out = experts[expert_idx](hidden_flat[token_positions]).float()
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

    for layer_idx, mlp_block, _ in moe_layers:
        hooks.append(mlp_block.register_forward_hook(_make_layer_hook(layer_idx, mlp_block)))

    start_time = time.time()
    model.eval()
    with torch.no_grad():
        for seq_idx, token_seq in enumerate(cal_seqs):
            input_ids = torch.tensor([token_seq], dtype=torch.long, device=device)
            model(input_ids=input_ids)
            if (seq_idx + 1) % 24 == 0 or seq_idx + 1 == len(cal_seqs):
                log_message(f"[profile] {seq_idx + 1}/{len(cal_seqs)} seqs | {time.time() - start_time:.1f}s")

    for hook_handle in hooks + qat_hooks:
        hook_handle.remove()

    stats_list: List[LayerProfileStats] = []
    hope_f_by_layer: Dict[int, np.ndarray] = {}
    for layer_idx, _, _ in moe_layers:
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

    qat_real_inputs: Dict[int, torch.Tensor] = {}
    for expert_idx, chunks in captured_down_inputs.items():
        if chunks:
            qat_real_inputs[expert_idx] = torch.cat(chunks, dim=0)
    log_message(
        f"[qat-capture] layer {first_layer_idx}: captured real down_proj inputs for "
        f"{len(qat_real_inputs)} experts (max {max((t.shape[0] for t in qat_real_inputs.values()), default=0)} tokens)"
    )
    return stats_list, hope_f_by_layer, qat_real_inputs


def set_layer_masks(
    moe_layers: Sequence[Tuple[int, nn.Module, nn.Module]],
    keep_map: Optional[Dict[int, List[int]]],
    num_experts: int,
    device: torch.device,
) -> None:
    """Install boolean keep masks on every wrapped MoE router (None restores unpruned routing)."""
    for layer_idx, mlp_block, _ in moe_layers:
        if keep_map is None:
            mlp_block.gate.keep_mask = None
        else:
            keep_mask = torch.zeros(num_experts, dtype=torch.bool, device=device)
            keep_mask[keep_map[layer_idx]] = True
            mlp_block.gate.keep_mask = keep_mask


def select_trainable_parameters(student: nn.Module, trainable_mode: str, device: torch.device) -> List[nn.Parameter]:
    """Enable an identical parameter subset across recovery runs, guarding AdamW VRAM."""
    for param in student.parameters():
        param.requires_grad_(False)

    if trainable_mode == "router+norm":
        patterns = (".gate.", "norm")
        allow_experts = False
    elif trainable_mode == "trunk":
        patterns = (".gate.", "norm", ".o_proj.", ".q_proj.", ".k_proj.", ".v_proj.")
        allow_experts = False
    elif trainable_mode == "trunk+down":
        patterns = (".gate.", "norm", ".o_proj.", ".q_proj.", ".k_proj.", ".v_proj.", ".down_proj.")
        allow_experts = True
    else:
        raise ValueError(
            f"Unsupported trainable_mode={trainable_mode!r}; expected 'router+norm', 'trunk', or 'trunk+down'"
        )

    selected: List[nn.Parameter] = []
    for name, param in student.named_parameters():
        if not any(token in name for token in patterns):
            continue
        if ".experts." in name and not allow_experts:
            continue
        param.requires_grad_(True)
        selected.append(param)

    adam_state_gb = (sum(param.numel() for param in selected) * 8.0) / (1024 ** 3)
    free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
    free_gb = free_bytes / (1024 ** 3)
    if adam_state_gb * 1.35 > free_gb:
        raise RuntimeError(
            f"trainable_mode={trainable_mode!r} needs ~{adam_state_gb:.2f} GiB AdamW states "
            f"(plus activation headroom), but only {free_gb:.2f} GiB is free on {device}"
        )
    return selected


def run_recovery_stage(
    student: Any,
    teacher: Optional[Any],
    cached_teacher_topk: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]],
    cal_seqs: Sequence[Sequence[int]],
    val_seqs: Sequence[Sequence[int]],
    val_teacher_lp: Sequence[torch.Tensor],
    steps: int,
    on_policy: bool,
    rollout_new_tokens: int,
    learning_rate: float,
    reverse_kl_mix: float,
    trainable_mode: str,
    eos_token_id: Optional[int],
    device: torch.device,
    label: str,
) -> Dict[str, Any]:
    """Run one fair recovery stage (Off-Policy FKL OR On-Policy ShortOPD) with exact telemetry."""
    if teacher is student:
        raise ValueError("teacher and student must be distinct modules; refusing fake self-distillation")
    if on_policy and teacher is None:
        raise ValueError("on_policy ShortOPD requires a distinct frozen teacher module on GPU")
    if not on_policy and teacher is None and cached_teacher_topk is None:
        raise ValueError("off_policy recovery requires either a frozen teacher module or cached_teacher_topk")

    trainable_params = select_trainable_parameters(student, trainable_mode=trainable_mode, device=device)
    trainable_millions = sum(param.numel() for param in trainable_params) / 1e6
    log_message(
        f"[{label}] on_policy={on_policy} | mode={trainable_mode} | trainable={trainable_millions:.2f}M "
        f"| steps={steps} | rkl_mix={reverse_kl_mix}"
    )

    optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=0.0)
    opd_config = ShortOPDConfig(min_repeat_ngram=4, max_repeat_cycles=3, reverse_kl_mix=reverse_kl_mix)
    rng = np.random.default_rng(7)
    start_time = time.time()
    saved_pct_sum = 0.0
    saved_count = 0
    skipped_empty_rollouts = 0
    total_trained_tokens = 0

    best_eval = _evaluate_model(student, val_seqs, val_teacher_lp, device)["metrics"]
    best_snapshot = {name: param.detach().cpu().clone() for name, param in student.named_parameters() if param.requires_grad}

    for step_idx in range(1, steps + 1):
        sample_idx = int(rng.integers(0, len(cal_seqs)))
        token_seq = cal_seqs[sample_idx]

        if on_policy:
            prompt_len = max(64, len(token_seq) // 2)
            prompt_ids = torch.tensor([token_seq[:prompt_len]], dtype=torch.long, device=device)
            prompt_mask = torch.ones_like(prompt_ids)
            pad_id = eos_token_id if eos_token_id is not None else int(token_seq[-1])
            student.eval()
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
                skipped_empty_rollouts += 1
                continue
            saved_pct_sum += saved_pct
            saved_count += 1
            input_ids = torch.tensor([trimmed_seq], dtype=torch.long, device=device)
            valid_mask = torch.zeros(input_ids.shape[1] - 1, dtype=torch.bool, device=device)
            valid_mask[max(0, prompt_len - 1) :] = True
            if int(valid_mask.sum().item()) == 0:
                skipped_empty_rollouts += 1
                continue
        else:
            input_ids = torch.tensor([token_seq], dtype=torch.long, device=device)
            valid_mask = torch.ones(input_ids.shape[1] - 1, dtype=torch.bool, device=device)

        student.train()
        student_logits = student(input_ids=input_ids).logits[0, :-1, :]
        if teacher is not None:
            with torch.no_grad():
                teacher_logits = teacher(input_ids=input_ids).logits[0, :-1, :]
            loss, loss_stats = compute_mixed_opd_kl_loss(
                student_logits,
                teacher_logits,
                valid_mask,
                temperature=opd_config.temperature,
                reverse_kl_mix=opd_config.reverse_kl_mix,
            )
        else:
            assert cached_teacher_topk is not None
            topk_idx, topk_lp = cached_teacher_topk[sample_idx]
            loss, loss_stats = compute_cached_topk_fkl_loss(
                student_logits,
                topk_idx,
                topk_lp,
                temperature=opd_config.temperature,
            )

        total_trained_tokens += int(loss_stats["active_tokens"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()

        if step_idx == 1 or step_idx % 15 == 0 or step_idx == steps:
            log_message(
                f"  [{label} step {step_idx:03d}/{steps}] FKL={loss_stats['forward_kl']:.4f} "
                f"RKL={loss_stats['reverse_kl']:.4f} toks={int(loss_stats['active_tokens'])} "
                f"total_toks={total_trained_tokens} elapsed={time.time() - start_time:.1f}s"
            )
        if step_idx % max(15, steps // 3) == 0 or step_idx == steps:
            eval_metrics = _evaluate_model(student, val_seqs, val_teacher_lp, device)["metrics"]
            log_message(
                f"  [{label} VAL step {step_idx:03d}] KLD={eval_metrics['mean_kld']:.4f} "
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
        "skipped_empty_rollouts": skipped_empty_rollouts,
        "total_trained_tokens": total_trained_tokens,
        "elapsed_seconds": round(time.time() - start_time, 2),
        "trainable_params_m": round(trainable_millions, 2),
        "used_cached_topk_teacher": teacher is None,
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
    parser.add_argument("--rollout-new-tokens", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--trainable-mode", choices=("router+norm", "trunk", "trunk+down"), default="trunk")
    parser.add_argument("--dtype", choices=("auto", "bf16", "fp16"), default="auto")
    parser.add_argument("--skip-recovery", action="store_true", default=False)
    parser.add_argument("--include-oneshot-opd", action="store_true", default=True)
    parser.add_argument("--teacher-cache-topk", type=int, default=256)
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
    moe_layers = find_moe_layers(model)
    moe_cfg = detect_model_moe_config(model)
    num_experts = moe_cfg["num_experts"]
    top_k = moe_cfg["top_k"]
    norm_topk_prob = moe_cfg["norm_topk_prob"]
    target_k = int(round(num_experts * (1.0 - args.prune_frac)))
    mid_k = int(round(num_experts * (1.0 - 0.5 * args.prune_frac)))
    log_message(
        f"Detected {len(moe_layers)} MoE layers | E={num_experts} | top_k={top_k} "
        f"| norm_topk={norm_topk_prob} | mid_k={mid_k} | target_k={target_k}"
    )

    # Step 1: Wrap routers once for zero-reload structural masking ablations.
    for _, mlp_block, gate_module in moe_layers:
        mlp_block.gate = MaskingRouterWrapper(gate_module)

    baseline_res = _evaluate_model(model, val_seqs, None, device)
    val_teacher_lp = baseline_res["teacher_lp"]
    log_message(f"BASELINE {num_experts}E: {baseline_res['metrics']}")

    # Step 2: Single calibration pass collecting exact Gram, REAP, Freq, HOPE, and real QAT inputs.
    stats_list, hope_f_map, qat_real_inputs = collect_exact_and_hope_stats(
        model, moe_layers, cal_seqs, num_experts, top_k, norm_topk_prob, device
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

    # Step 3: Exact apples-to-apples one-shot pruning comparison at identical budget.
    one_shot_maps: Dict[str, Dict[int, List[int]]] = {}
    for method_name in ("freq", "reap_mean", "reap_mass", "maple_v2_gram"):
        one_shot_maps[method_name] = {
            layer_stat.layer_idx: solve_layer_pruning(
                layer_stat, target_experts=target_k, method=method_name, normalize_passes=False
            ).keep_indices
            for layer_stat in stats_list
        }
    one_shot_maps["hope_unsigned_slsqp"] = {
        layer_idx: solve_hope_slsqp_qp(hope_f_map[layer_idx], num_prune=num_experts - target_k, maxiter=200)[0]
        for layer_idx, _, _ in moe_layers
    }
    dp_result = optimize_nonuniform_allocation(
        stats_list,
        avg_target_k=target_k,
        k_min=max(top_k, target_k // 2),
        k_max=min(num_experts, int(target_k * 1.5)),
        step=max(2, num_experts // 16),
        method="maple_v2_gram",
        use_pass_count_weighting=False,
        normalize_passes=False,
    )
    one_shot_maps["maple_v3_dp_nonuniform"] = dp_result.keep_maps

    for method_name, keep_map in one_shot_maps.items():
        set_layer_masks(moe_layers, keep_map, num_experts, device)
        eval_metrics = _evaluate_model(model, val_seqs, val_teacher_lp, device)["metrics"]
        report["one_shot"][method_name] = eval_metrics
        log_message(
            f"ONE-SHOT {method_name:24s} -> KLD={eval_metrics['mean_kld']:.4f} "
            f"| PPL={eval_metrics['ppl']:.4f} | Top1={eval_metrics['top1_pct']:.2f}%"
        )

    write_universal_manifest(
        out_path=out_dir / "maple_v3_universal_manifest.json",
        model_id=args.model_id,
        num_experts_orig=num_experts,
        keep_map=one_shot_maps["maple_v3_dp_nonuniform"],
        default_quant_format="MXFP4",
    )

    # Step 4: Save pristine student weights and choose honest teacher placement (never self-distill).
    if args.skip_recovery:
        log_message("[skip] --skip-recovery set; skipping Stage 3 distillation")
        report["recovery"]["skipped_reason"] = "--skip-recovery"
    else:
        set_layer_masks(moe_layers, None, num_experts, device)
        pristine_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        can_fit_dual_gpu = total_vram_gb >= (model_weights_gb * 2.0 + 3.0)
        gpu_teacher: Optional[nn.Module] = None
        cached_teacher_topk: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None

        if can_fit_dual_gpu:
            log_message(
                f"[teacher] Dual-GPU teacher+student fits ({model_weights_gb * 2.0:.1f} GB < {total_vram_gb:.1f} GiB); "
                "loading frozen teacher on GPU"
            )
            gpu_teacher = AutoModelForCausalLM.from_pretrained(
                args.model_id, dtype=load_dtype, trust_remote_code=True
            ).to(device)
            gpu_teacher.eval()
            for param in gpu_teacher.parameters():
                param.requires_grad_(False)
        else:
            log_message(
                f"[teacher] VRAM {total_vram_gb:.1f} GiB cannot hold two 16-bit copies ({model_weights_gb * 2.0:.1f} GB); "
                f"caching real teacher top-{args.teacher_cache_topk} logits on CPU for honest Off-Policy FKL"
            )
            cached_teacher_topk = cache_teacher_topk_logits(
                model, cal_seqs, device=device, topk=args.teacher_cache_topk
            )
            report["teacher_cache_topk"] = args.teacher_cache_topk

        eos_token_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else None

        # Step 5A: One-shot MAPLE v3 + Off-Policy Forward KL (pure mode-covering baseline).
        set_layer_masks(moe_layers, one_shot_maps["maple_v3_dp_nonuniform"], num_experts, device)
        report["recovery"]["maple_v3_offpolicy_fkl"] = run_recovery_stage(
            student=model,
            teacher=gpu_teacher,
            cached_teacher_topk=cached_teacher_topk,
            cal_seqs=cal_seqs,
            val_seqs=val_seqs,
            val_teacher_lp=val_teacher_lp,
            steps=args.steps,
            on_policy=False,
            rollout_new_tokens=args.rollout_new_tokens,
            learning_rate=args.lr,
            reverse_kl_mix=0.0,
            trainable_mode=args.trainable_mode,
            eos_token_id=eos_token_id,
            device=device,
            label="OffPolicy-FKL",
        )

        if gpu_teacher is not None:
            # Step 5B (optional ablation): One-shot 50% + ShortOPD to isolate on-policy vs progressive gains.
            if args.include_oneshot_opd:
                model.load_state_dict(pristine_state, strict=True)
                set_layer_masks(moe_layers, one_shot_maps["maple_v3_dp_nonuniform"], num_experts, device)
                report["recovery"]["maple_v3_oneshot_shortopd"] = run_recovery_stage(
                    student=model,
                    teacher=gpu_teacher,
                    cached_teacher_topk=None,
                    cal_seqs=cal_seqs,
                    val_seqs=val_seqs,
                    val_teacher_lp=val_teacher_lp,
                    steps=args.steps,
                    on_policy=True,
                    rollout_new_tokens=args.rollout_new_tokens,
                    learning_rate=args.lr,
                    reverse_kl_mix=0.5,
                    trainable_mode=args.trainable_mode,
                    eos_token_id=eos_token_id,
                    device=device,
                    label="OneShot-ShortOPD-50pct",
                )

            # Step 5C: Progressive 2-stage MAPLE v4 (25% -> ShortOPD -> 50% -> ShortOPD).
            model.load_state_dict(pristine_state, strict=True)
            dp_mid = optimize_nonuniform_allocation(
                stats_list,
                avg_target_k=mid_k,
                k_min=max(top_k, mid_k // 2),
                k_max=num_experts,
                step=max(2, num_experts // 16),
                method="maple_v2_gram",
                use_pass_count_weighting=False,
                normalize_passes=False,
            )
            set_layer_masks(moe_layers, dp_mid.keep_maps, num_experts, device)
            stage1_res = run_recovery_stage(
                student=model,
                teacher=gpu_teacher,
                cached_teacher_topk=None,
                cal_seqs=cal_seqs,
                val_seqs=val_seqs,
                val_teacher_lp=val_teacher_lp,
                steps=max(15, args.steps // 2),
                on_policy=True,
                rollout_new_tokens=args.rollout_new_tokens,
                learning_rate=args.lr,
                reverse_kl_mix=0.5,
                trainable_mode=args.trainable_mode,
                eos_token_id=eos_token_id,
                device=device,
                label="ShortOPD-Stage1-25pct",
            )
            set_layer_masks(moe_layers, one_shot_maps["maple_v3_dp_nonuniform"], num_experts, device)
            stage2_res = run_recovery_stage(
                student=model,
                teacher=gpu_teacher,
                cached_teacher_topk=None,
                cal_seqs=cal_seqs,
                val_seqs=val_seqs,
                val_teacher_lp=val_teacher_lp,
                steps=args.steps,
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
        else:
            log_message(
                "[skip] On-policy ShortOPD requires dual-GPU teacher+student VRAM; "
                "recorded honest one-shot shootout + cached-teacher Off-Policy FKL."
            )
            report["recovery"]["shortopd_skipped_reason"] = (
                f"Dual 16-bit teacher+student needs ~{model_weights_gb * 2.0 + 3.0:.1f} GiB; GPU has {total_vram_gb:.1f} GiB"
            )

        del pristine_state
        gc.collect()
        torch.cuda.empty_cache()

    # Step 6: Evaluate L2-anchored 2-bit block-scale QAT on REAL captured layer-0 activations.
    if qat_real_inputs:
        best_expert_idx = max(qat_real_inputs.keys(), key=lambda idx: qat_real_inputs[idx].shape[0])
        real_down_x = qat_real_inputs[best_expert_idx].to(device=device, dtype=torch.float32)
        target_expert = moe_layers[0][1].experts[best_expert_idx]
        if hasattr(target_expert, "down_proj") and real_down_x.shape[0] >= 16:
            w_down = target_expert.down_proj.weight.detach().float()
            _, qat_stats = calibrate_layer_block_scales(
                w_down,
                real_down_x,
                BlockQuantConfig(num_bits=2, block_size=32, anchor_weight=1e-3),
                steps=50,
                lr_scale=0.05,
            )
            qat_stats["layer_idx"] = moe_layers[0][0]
            qat_stats["expert_idx"] = best_expert_idx
            qat_stats["real_activation_tokens"] = int(real_down_x.shape[0])
            report["block_scale_qat_real_2bit"] = qat_stats
            log_message(
                f"BLOCK-SCALE QAT (REAL L{moe_layers[0][0]} E{best_expert_idx}, "
                f"{real_down_x.shape[0]} tokens, 2-bit): MSE drop={qat_stats['mse_reduction_pct']:.2f}%"
            )

    report_path = out_dir / "shootout_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log_message(f"SHOOTOUT COMPLETE -> {report_path}")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
