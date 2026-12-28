"""MAPLE ShortOPD: On-Policy Self-Distillation Recovery with Repetitive-Suffix Truncation.

Inspired by ShortOPD (arXiv:2607.13124) and LOOP (arXiv:2610.25679):
  - Off-policy distillation (feeding teacher gold text to the pruned student) leaves a
    fatal exposure-bias gap during autoregressive decoding: once a pruned model makes
    one small mistake, it drifts into unseen states where loops and hallucinations explode.
  - ShortOPD fixes this by training directly on SHORT student-generated rollouts,
    cutting wasted tokens whenever the student enters a repetitive suffix loop, and
    minimizing token-level Reverse/Forward KL against the frozen unpruned teacher on
    the student's OWN trajectories.
  - Combined with progressive 2-stage pruning (25% -> ShortOPD -> 50% -> ShortOPD +
    block-scale QAT), this targets genuine 95-99% reasoning retention instead of the
    one-shot ~70-85% ceiling of REAP, HOPE, EvoESAP, and OMP-MoE.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ShortOPDConfig:
    """Hyperparameters for ShortOPD on-policy rollout trimming and KL recovery."""

    min_repeat_ngram: int = 4
    max_repeat_cycles: int = 3
    temperature: float = 1.0
    reverse_kl_mix: float = 0.5  # 0.0 = pure Forward KL, 1.0 = pure Reverse KL (mode-seeking)
    ce_anchor_weight: float = 0.02


def detect_repetitive_suffix_cut(
    token_ids: Sequence[int],
    min_ngram: int = 4,
    max_cycles: int = 3,
) -> int:
    """Return effective token length after truncating trailing repetitive loops.

    Example: `[a, b, c, d, x, y, z, w, x, y, z, w, x, y, z, w]` with min_ngram=4,
    max_cycles=2 cuts right after the second repetition so compute never burns on
    dead loop tokens while keeping the exact token where the loop started for KL penalty!
    """
    seq_len = len(token_ids)
    max_period = min(64, seq_len // max_cycles)
    for period in range(min_ngram, max_period + 1):
        # Match the trailing block backwards across ALL consecutive repeats (not just max_cycles).
        block = list(token_ids[seq_len - period : seq_len])
        repeats = 1
        while seq_len - (repeats + 1) * period >= 0:
            start = seq_len - (repeats + 1) * period
            if list(token_ids[start : start + period]) == block:
                repeats += 1
            else:
                break
        if repeats >= max_cycles:
            # Keep the first occurrence + one repeat so teacher KL actively penalizes looping.
            return seq_len - repeats * period + 2 * period
    return seq_len


def compute_mixed_opd_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    valid_mask: torch.Tensor,
    temperature: float = 1.0,
    reverse_kl_mix: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute exact Jensen-balanced Forward + Reverse KL over student-generated tokens.

    Exact formula (per valid position t, T = temperature):
      p = softmax(teacher_logits / T),   q = softmax(student_logits / T)
      FKL = sum_v p_v (log p_v - log q_v)   (mode-covering: prevents dropping valid paths)
      RKL = sum_v q_v (log q_v - log p_v)   (mode-seeking: stops student from hallucinating tails!)
      Loss = T^2 * ((1 - alpha) * FKL + alpha * RKL)
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0.0 <= reverse_kl_mix <= 1.0):
        raise ValueError(f"reverse_kl_mix must lie in [0, 1], got {reverse_kl_mix}")

    s_scaled = student_logits.float() / temperature
    t_scaled = teacher_logits.detach().float() / temperature

    log_q = F.log_softmax(s_scaled, dim=-1)
    log_p = F.log_softmax(t_scaled, dim=-1)
    q_prob = torch.exp(log_q)
    p_prob = torch.exp(log_p)

    fkl_tok = (p_prob * (log_p - log_q)).sum(dim=-1)
    rkl_tok = (q_prob * (log_q - log_p)).sum(dim=-1)
    mask_f = valid_mask.float()
    denom = mask_f.sum().clamp(min=1.0)

    mean_fkl = (fkl_tok * mask_f).sum() / denom
    mean_rkl = (rkl_tok * mask_f).sum() / denom
    total_loss = (temperature ** 2) * ((1.0 - reverse_kl_mix) * mean_fkl + reverse_kl_mix * mean_rkl)

    return total_loss, {
        "forward_kl": float(mean_fkl.detach().item()),
        "reverse_kl": float(mean_rkl.detach().item()),
        "active_tokens": float(denom.detach().item()),
    }


def trim_rollout_batch(
    rollouts: List[List[int]],
    config: ShortOPDConfig,
) -> Tuple[List[List[int]], float]:
    """Trim repetitive trailing loops across a batch of student rollouts and report tokens saved."""
    trimmed: List[List[int]] = []
    orig_total = 0
    kept_total = 0
    for seq in rollouts:
        orig_total += len(seq)
        cut = detect_repetitive_suffix_cut(
            seq,
            min_ngram=config.min_repeat_ngram,
            max_cycles=config.max_repeat_cycles,
        )
        trimmed.append(seq[:cut])
        kept_total += cut
    saved_pct = (1.0 - float(kept_total) / max(1, orig_total)) * 100.0
    return trimmed, saved_pct
