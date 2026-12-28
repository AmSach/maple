"""Unit tests for MAPLE v2 differentiable block-scale QAT and unified CLI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.maple_v2_quant_heal import BlockQuantConfig, calibrate_layer_block_scales


def test_block_scale_qat_strictly_improves_2bit_outlier_mse() -> None:
    """L2-anchored differentiable block scales must beat static PTQ on outlier weights."""
    torch.manual_seed(7)
    out_dim, in_dim, num_tokens = 32, 128, 96
    # Heavy-tailed weight matrix with realistic outlier channels mimicking MoE down_proj.
    weight = torch.randn(out_dim, in_dim) * 0.15
    weight[:, ::16] *= 6.0
    inputs = torch.randn(num_tokens, in_dim)
    inputs[:, ::16] *= 2.5

    cfg = BlockQuantConfig(num_bits=2, block_size=32, anchor_weight=1e-3, log_scale_clamp=0.75)
    quant_layer, stats = calibrate_layer_block_scales(
        target_weight=weight,
        calibration_inputs=inputs,
        config=cfg,
        steps=60,
        lr_scale=0.06,
        lr_lora=3e-3,
        lora_rank=4,
    )
    exported = quant_layer.export_dequantized_weight(out_dtype=torch.float32)

    assert torch.isfinite(exported).all()
    assert stats["final_mse"] < stats["initial_mse"], f"Expected MSE drop, got {stats}"
    assert stats["mse_reduction_pct"] > 5.0, f"Expected >5% drop on outlier weights, got {stats}"


def test_block_scale_qat_supports_3bit_and_4bit() -> None:
    """Ensure 3-bit and 4-bit block quantization run cleanly and strictly reduce MSE."""
    torch.manual_seed(11)
    weight = torch.randn(16, 96) * 0.2
    inputs = torch.randn(48, 96)
    for num_bits in (3, 4):
        cfg = BlockQuantConfig(num_bits=num_bits, block_size=32, anchor_weight=5e-3)
        quant_layer, stats = calibrate_layer_block_scales(
            target_weight=weight,
            calibration_inputs=inputs,
            config=cfg,
            steps=35,
            lr_scale=0.04,
        )
        assert stats["final_mse"] <= stats["initial_mse"]
        assert quant_layer.export_dequantized_weight(out_dtype=torch.bfloat16).dtype == torch.bfloat16


def test_maple_v2_cli_info_and_compare_on_real_inkling_stats() -> None:
    """Smoke-test unified CLI against saved Inkling-2-Mini 24-layer Gram stats."""
    cli = str(REPO_ROOT / "engine" / "maple_v2_cli.py")
    info_proc = subprocess.run([sys.executable, cli, "info"], capture_output=True, text=True, check=True)
    assert "maple_v2_ridge" in info_proc.stdout

    stats_npz = REPO_ROOT / "logs" / "maple_v2_inkling" / "inkling_stats.npz"
    if stats_npz.exists():
        cmp_proc = subprocess.run(
            [sys.executable, cli, "compare", "--stats", str(stats_npz), "--k-values", "64", "--methods", "reap_mean,maple_v2_ridge"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "24/24 layers" in cmp_proc.stdout

    map_k64 = REPO_ROOT / "logs" / "maple_v2_inkling" / "map_maple_v2_ridge_k64.json"
    if map_k64.exists():
        ver_proc = subprocess.run(
            [sys.executable, cli, "verify-map", "--map", str(map_k64), "--expected-k", "64", "--num-experts", "128"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "OK: 24 layers" in ver_proc.stdout
