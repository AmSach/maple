"""Unit tests for engine-agnostic HF / vLLM / SGLang / TRT-LLM / MLX universal export."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from maple_export_hf_universal import (
    build_universal_deployment_manifest,
    slice_expert_tensors_numpy,
    write_universal_manifest,
)


def test_universal_manifest_handles_uniform_and_nonuniform_with_compressed_tensors(tmp_path: Path) -> None:
    """Manifest must expose exact backend compatibility and protect routers in compressed-tensors."""
    keep_nonunif = {0: [0, 2, 5, 7], 1: [1, 3]}
    layer_bits = {0: 2.0, 1: 4.0}
    out_file = write_universal_manifest(
        out_path=tmp_path / "manifest.json",
        model_id="Qwen/Qwen3-30B-A3B",
        num_experts_orig=8,
        keep_map=keep_nonunif,
        layer_bits=layer_bits,
        default_quant_format="MXFP4",
    )
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["uniform_experts"] is False
    assert data["num_experts_per_layer"] == [4, 2]
    assert data["expert_retention_pct"] == 37.5
    assert data["quantization_config"]["quant_method"] == "compressed-tensors"
    assert any("gate" in pat for pat in data["quantization_config"]["ignore"])
    assert data["backend_support"]["vllm"] == "requires_per_layer_moe_wrapper"
    assert data["backend_support"]["sglang"] == "requires_ragged_metadata_table"

    uniform = build_universal_deployment_manifest(
        model_id="openai/gpt-oss-20b",
        num_experts_orig=8,
        keep_map={0: [0, 1, 2, 3], 1: [4, 5, 6, 7]},
        default_quant_format="NVFP4",
    )
    assert uniform["uniform_experts"] is True
    assert uniform["backend_support"]["vllm"] == "native"
    assert uniform["backend_support"]["sglang"] == "native"
    assert uniform["backend_support"]["tensorrt_llm"] == "native"
    assert uniform["backend_support"]["mlx"] == "native"


def test_slice_expert_tensors_numpy_preserves_axis0_bijection() -> None:
    """Router rows and stacked expert weights must slice identically on axis 0."""
    router_w = np.arange(8 * 4, dtype=np.float32).reshape(8, 4)
    exp_w = np.arange(8 * 3 * 4, dtype=np.float32).reshape(8, 3, 4)
    norm_w = np.ones(4, dtype=np.float32)

    sliced = slice_expert_tensors_numpy(
        {"gate.weight": router_w, "experts.w1": exp_w, "input_norm.weight": norm_w},
        keep_indices=[1, 4, 7],
        num_experts_orig=8,
    )
    assert sliced["gate.weight"].shape == (3, 4)
    assert sliced["experts.w1"].shape == (3, 3, 4)
    assert np.array_equal(sliced["gate.weight"][1], router_w[4])
    assert np.array_equal(sliced["experts.w1"][2], exp_w[7])
    assert np.array_equal(sliced["input_norm.weight"], norm_w)
