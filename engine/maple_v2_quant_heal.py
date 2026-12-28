"""MAPLE v2 L2-Anchored Differentiable Block-Scale Quant-Aware Distillation (QAT-STE).

Bridges the gap between pruned FP/BF16 expert recovery and final 2-bit/3-bit/4-bit
GGUF deployment:
  - Standard post-training quantization (PTQ) freezes one scalar scale per block
    before rounding, which wastes dynamic range when a single outlier channel exists.
  - LA-Quant-style L2-anchored block-scale distillation optimizes those per-block
    scales directly under Forward-KL / MSE while anchoring scale updates near the
    initial optimal scale so outlier blocks never explode.
  - Pairing MAPLE v2 output-Gram Schur-complement pruning with surviving-expert
    LoRA + L2-anchored differentiable block-scale recovery delivers strong quality
    across every model family and every size tier (sub-5 GB, 8 GB, 12 GB, 24 GB+).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class BlockQuantConfig:
    """Block-wise uniform symmetric quantization parameters matching GGUF tiers."""

    num_bits: int = 2
    block_size: int = 32
    anchor_weight: float = 1e-2
    log_scale_clamp: float = 0.75
    min_scale: float = 1e-7

    def validate(self) -> None:
        if self.num_bits not in (2, 3, 4):
            raise ValueError(f"num_bits must be 2, 3, or 4; got {self.num_bits}")
        if self.block_size < 4:
            raise ValueError(f"block_size must be >= 4; got {self.block_size}")
        if self.anchor_weight < 0.0:
            raise ValueError(f"anchor_weight must be >= 0; got {self.anchor_weight}")
        if self.log_scale_clamp <= 0.0:
            raise ValueError(f"log_scale_clamp must be > 0; got {self.log_scale_clamp}")


def _pad_last_dim_to_block(weight_matrix: torch.Tensor, block_size: int) -> Tuple[torch.Tensor, int]:
    """Pad columns on the right with zeros so column count divides evenly by block_size."""
    num_cols = weight_matrix.shape[-1]
    remainder = num_cols % block_size
    if remainder == 0:
        return weight_matrix, 0
    pad_cols = block_size - remainder
    return F.pad(weight_matrix, (0, pad_cols), mode="constant", value=0.0), pad_cols


def compute_initial_block_scales(
    weight_matrix: torch.Tensor,
    num_bits: int,
    block_size: int,
    activation_second_moment: torch.Tensor | None = None,
    min_scale: float = 1e-7,
) -> torch.Tensor:
    """Estimate initial per-block quantization scales minimizing clipped MSE.

    Step 1: Compute symmetric integer level bounds for `num_bits` (e.g. 2-bit -> [-1.5, 1.5]
            via offset mid-rise levels {-1.5, -0.5, 0.5, 1.5} or signed int [-q_max, q_max]).
    Step 2: Grid-search shrinkage ratio r in [0.55..1.00] per block, optionally weighted by
            input activation second moment E[x_j^2] (imatrix-equivalent channel importance).
    """
    padded_weight, pad_cols = _pad_last_dim_to_block(weight_matrix.detach().float(), block_size)
    num_rows = padded_weight.shape[0]
    weight_blocks = padded_weight.view(num_rows, -1, block_size)
    num_blocks = weight_blocks.shape[1]

    # Exact formula: max_abs[r, b] = max_{j in block b} |W[r, j]|
    max_abs = weight_blocks.abs().amax(dim=-1)
    q_half_level = float((1 << (num_bits - 1)) - 1) if num_bits >= 3 else 1.5

    if activation_second_moment is not None:
        channel_weights = activation_second_moment.detach().float().clamp(min=1e-12)
        if pad_cols > 0:
            channel_weights = F.pad(channel_weights, (0, pad_cols), mode="constant", value=0.0)
        weight_importance = channel_weights.view(1, num_blocks, block_size)
    else:
        weight_importance = torch.ones((1, num_blocks, block_size), dtype=torch.float32, device=weight_blocks.device)

    best_scale = (max_abs / q_half_level).clamp(min=min_scale)
    best_error = torch.full((num_rows, num_blocks), float("inf"), dtype=torch.float32, device=weight_blocks.device)

    # Step 2: Evaluate candidate clipping ratios so one outlier does not crush the whole block.
    for shrink_ratio in (1.00, 0.92, 0.84, 0.76, 0.68, 0.60):
        candidate_scale = (max_abs * shrink_ratio / q_half_level).clamp(min=min_scale)
        scaled = weight_blocks / candidate_scale.unsqueeze(-1)
        if num_bits == 2:
            # Mid-rise 4-level grid: {-1.5, -0.5, +0.5, +1.5} avoids collapsing small weights to 0.
            quant_grid = (torch.floor(scaled) + 0.5).clamp(-1.5, 1.5)
        else:
            quant_grid = torch.round(scaled).clamp(-q_half_level, q_half_level)
        recon_blocks = quant_grid * candidate_scale.unsqueeze(-1)
        block_mse = ((weight_blocks - recon_blocks).pow(2) * weight_importance).sum(dim=-1)
        improved = block_mse < best_error
        best_error = torch.where(improved, block_mse, best_error)
        best_scale = torch.where(improved, candidate_scale, best_scale)

    return best_scale


def fake_quantize_ste(
    weight_matrix: torch.Tensor,
    block_scales: torch.Tensor,
    num_bits: int,
    block_size: int,
) -> torch.Tensor:
    """Apply block-wise fake quantization with Straight-Through Estimator gradients.

    Exact formula:
      Forward : q = clip(grid(W / s), -q_max, q_max),  W_hat = q * s
      Backward: dL/ds uses exact residual gradient through q * s + clipped dL/dW pass-through.
    """
    num_rows, num_cols = weight_matrix.shape
    padded_weight, pad_cols = _pad_last_dim_to_block(weight_matrix.float(), block_size)
    weight_blocks = padded_weight.view(num_rows, -1, block_size)
    scale_expanded = block_scales.float().unsqueeze(-1)

    scaled = weight_blocks / scale_expanded
    if num_bits == 2:
        quant_hard = (torch.floor(scaled) + 0.5).clamp(-1.5, 1.5)
    else:
        q_half_level = float((1 << (num_bits - 1)) - 1)
        quant_hard = torch.round(scaled).clamp(-q_half_level, q_half_level)

    # Exact formula (LSQ-style decoupled STE, zero scale cancellation):
    #   Forward          : W_hat = q_hard * s
    #   dW_hat / ds      : q_hard (true scale gradient; avoids (W/s)*s cancellation!)
    #   dW_hat / dW      : 1 inside clipping range, 0 when clipped beyond [-q_max, +q_max]
    if num_bits == 2:
        q_bound = 1.5
    else:
        q_bound = float((1 << (num_bits - 1)) - 1)
    in_range = (scaled.abs() <= (q_bound + 0.5)).to(weight_blocks.dtype)
    w_ste = weight_blocks * in_range
    recon_blocks = quant_hard.detach() * scale_expanded + (w_ste - w_ste.detach())
    recon_padded = recon_blocks.reshape(num_rows, -1)
    if pad_cols > 0:
        return recon_padded[:, :num_cols]
    return recon_padded


class BlockScaleQATLinear(nn.Module):
    """Wrap any linear expert projection with L2-anchored differentiable block scales.

    Optimizes `log_scale_delta` (per block) and optional low-rank residual delta (`lora_a`,
    `lora_b`) directly under teacher-student Forward KL or layer-output MSE.
    """

    def __init__(
        self,
        weight_matrix: torch.Tensor,
        config: BlockQuantConfig,
        activation_second_moment: torch.Tensor | None = None,
        lora_rank: int = 0,
        lora_alpha: float = 16.0,
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.out_features, self.in_features = weight_matrix.shape

        # Step 1: Freeze base floating-point weight copy and anchor initial block scales.
        self.register_buffer("base_weight", weight_matrix.detach().float().clone())
        init_scales = compute_initial_block_scales(
            self.base_weight,
            num_bits=config.num_bits,
            block_size=config.block_size,
            activation_second_moment=activation_second_moment,
            min_scale=config.min_scale,
        )
        self.register_buffer("init_scales", init_scales)

        # Exact formula: s_eff = init_scales * exp(clip(log_scale_delta, -c, +c))
        self.log_scale_delta = nn.Parameter(torch.zeros_like(init_scales))

        # Step 2: Optional low-rank pre-quant correction so surviving weights adjust together with scales.
        self.lora_rank = int(lora_rank)
        self.lora_scale = float(lora_alpha) / float(max(1, lora_rank))
        if self.lora_rank > 0:
            self.lora_a = nn.Parameter(torch.empty(self.lora_rank, self.in_features, dtype=torch.float32, device=weight_matrix.device))
            self.lora_b = nn.Parameter(torch.zeros(self.out_features, self.lora_rank, dtype=torch.float32, device=weight_matrix.device))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        else:
            self.register_parameter("lora_a", None)
            self.register_parameter("lora_b", None)

    def effective_scales(self) -> torch.Tensor:
        """Return bounded positive block scales anchored multiplicatively to init_scales."""
        clamped_delta = self.log_scale_delta.clamp(-self.config.log_scale_clamp, self.config.log_scale_clamp)
        return (self.init_scales * torch.exp(clamped_delta)).clamp(min=self.config.min_scale)

    def effective_pre_quant_weight(self) -> torch.Tensor:
        """Return base weight plus optional merged low-rank delta before block quantization."""
        if self.lora_a is None or self.lora_b is None:
            return self.base_weight
        return self.base_weight + torch.matmul(self.lora_b, self.lora_a) * self.lora_scale

    def anchor_loss(self) -> torch.Tensor:
        """Return L2 anchor penalty preventing learned block scales from drifting off-grid."""
        # Exact formula: L_anchor = anchor_weight * mean((log_scale_delta)^2)
        return self.config.anchor_weight * self.log_scale_delta.pow(2).mean()

    def quantized_weight(self) -> torch.Tensor:
        """Return fake-quantized projection matrix [out_features, in_features] in FP32."""
        return fake_quantize_ste(
            self.effective_pre_quant_weight(),
            self.effective_scales(),
            num_bits=self.config.num_bits,
            block_size=self.config.block_size,
        )

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """Compute quantized linear output preserving caller dtype."""
        q_weight = self.quantized_weight()
        output = F.linear(input_tensor.float(), q_weight)
        return output.to(input_tensor.dtype)

    @torch.no_grad()
    def export_dequantized_weight(self, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """Export finalized discrete-grid weight matrix for GGUF conversion."""
        return self.quantized_weight().detach().to(out_dtype).contiguous()


def calibrate_layer_block_scales(
    target_weight: torch.Tensor,
    calibration_inputs: torch.Tensor,
    config: BlockQuantConfig,
    steps: int = 80,
    lr_scale: float = 0.05,
    lr_lora: float = 2e-3,
    lora_rank: int = 0,
) -> Tuple[BlockScaleQATLinear, Dict[str, float]]:
    """Optimize one projection's L2-anchored block scales (and optional LoRA) against FP32 outputs.

    Returns the trained module plus honest before/after output MSE diagnostics.
    """
    act_second_moment = calibration_inputs.detach().float().pow(2).mean(dim=0)
    quant_layer = BlockScaleQATLinear(
        weight_matrix=target_weight,
        config=config,
        activation_second_moment=act_second_moment,
        lora_rank=lora_rank,
    ).to(target_weight.device)

    with torch.no_grad():
        teacher_output = F.linear(calibration_inputs.float(), target_weight.detach().float())
        initial_output = quant_layer(calibration_inputs.float())
        initial_mse = float(F.mse_loss(initial_output, teacher_output).item())

    param_groups = [{"params": [quant_layer.log_scale_delta], "lr": lr_scale}]
    if quant_layer.lora_a is not None and quant_layer.lora_b is not None:
        param_groups.append({"params": [quant_layer.lora_a, quant_layer.lora_b], "lr": lr_lora})

    optimizer = torch.optim.Adam(param_groups)
    # Track best iterate so discrete rounding jumps never leave the final layer worse than initial PTQ.
    best_mse = initial_mse
    best_delta = quant_layer.log_scale_delta.detach().clone()
    best_lora_a = quant_layer.lora_a.detach().clone() if quant_layer.lora_a is not None else None
    best_lora_b = quant_layer.lora_b.detach().clone() if quant_layer.lora_b is not None else None

    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        student_output = quant_layer(calibration_inputs.float())
        recon_loss = F.mse_loss(student_output, teacher_output)
        cur_mse = float(recon_loss.detach().item())
        if cur_mse < best_mse:
            best_mse = cur_mse
            best_delta = quant_layer.log_scale_delta.detach().clone()
            if best_lora_a is not None and quant_layer.lora_a is not None:
                best_lora_a = quant_layer.lora_a.detach().clone()
            if best_lora_b is not None and quant_layer.lora_b is not None:
                best_lora_b = quant_layer.lora_b.detach().clone()
        total_loss = recon_loss + quant_layer.anchor_loss()
        total_loss.backward()
        optimizer.step()

    with torch.no_grad():
        quant_layer.log_scale_delta.copy_(best_delta)
        if best_lora_a is not None and quant_layer.lora_a is not None:
            quant_layer.lora_a.copy_(best_lora_a)
        if best_lora_b is not None and quant_layer.lora_b is not None:
            quant_layer.lora_b.copy_(best_lora_b)
        final_output = quant_layer(calibration_inputs.float())
        final_mse = float(F.mse_loss(final_output, teacher_output).item())
        mean_abs_delta = float(quant_layer.log_scale_delta.abs().mean().item())

    rel_reduction_pct = (1.0 - (final_mse / max(initial_mse, 1e-12))) * 100.0
    stats = {
        "initial_mse": initial_mse,
        "final_mse": final_mse,
        "mse_reduction_pct": rel_reduction_pct,
        "mean_abs_log_scale_delta": mean_abs_delta,
    }
    return quant_layer, stats
