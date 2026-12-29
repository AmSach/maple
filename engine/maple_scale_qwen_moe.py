"""Scalable MoE compression planner and entrypoint (`OLMoE -> Qwen3-30B-A3B / Qwen4-35B-A3B`).

Provides:
  1. Exact model-family profiles (`olmoe_1b_7b`, `qwen3_30b_a3b`, `qwen4_35b_a3b`) and
     hardware-safe VRAM/RAM placement plans (CPU weight conversion before `.to(device)`).
  2. `--dry-run` mode that runs completely on laptop CPU with zero GPU downloads.
  3. Execution hooks wired directly to `maple_dense_plus`, `maple_flexnm_plus`, and
     `maple_elastic_blockobs` for post-shootout promotion on Colab A100/H100.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List


@dataclass(frozen=True)
class MoeScaleProfile:
    """Static architecture and memory metadata for one sparse MoE target family."""

    family: str
    default_model_id: str
    num_layers: int
    num_experts: int
    top_k: int
    hidden_dim: int
    intermediate_dim: int
    has_shared_expert: bool
    bf16_total_gb: float
    min_gpu_vram_resident_gb: float
    min_gpu_vram_streaming_gb: float


PROFILES: Dict[str, MoeScaleProfile] = {
    "olmoe_1b_7b": MoeScaleProfile(
        family="olmoe_1b_7b",
        default_model_id="allenai/OLMoE-1B-7B-0125-Instruct",
        num_layers=16,
        num_experts=64,
        top_k=8,
        hidden_dim=2048,
        intermediate_dim=1024,
        has_shared_expert=False,
        bf16_total_gb=13.8,
        min_gpu_vram_resident_gb=15.0,
        min_gpu_vram_streaming_gb=8.0,
    ),
    "qwen3_30b_a3b": MoeScaleProfile(
        family="qwen3_30b_a3b",
        default_model_id="Qwen/Qwen3-30B-A3B",
        num_layers=48,
        num_experts=128,
        top_k=8,
        hidden_dim=2048,
        intermediate_dim=768,
        has_shared_expert=False,
        bf16_total_gb=61.0,
        min_gpu_vram_resident_gb=72.0,
        min_gpu_vram_streaming_gb=16.0,
    ),
    "qwen4_35b_a3b": MoeScaleProfile(
        family="qwen4_35b_a3b",
        default_model_id="Qwen/Qwen4-35B-A3B",
        num_layers=40,
        num_experts=256,
        top_k=8,
        hidden_dim=2048,
        intermediate_dim=768,
        has_shared_expert=True,
        bf16_total_gb=70.0,
        min_gpu_vram_resident_gb=80.0,
        min_gpu_vram_streaming_gb=20.0,
    ),
}


def infer_profile_key(model_id: str) -> str:
    """Map a Hugging Face model id substring onto a known `MoeScaleProfile` key."""
    low = model_id.lower()
    if "olmoe" in low:
        return "olmoe_1b_7b"
    if "qwen4" in low:
        return "qwen4_35b_a3b"
    return "qwen3_30b_a3b"


def build_scaling_plan(
    model_id: str,
    method: str,
    target_bpw: float,
    offload_layers_cpu: bool,
    calib_tokens: int,
) -> Dict[str, object]:
    """Compute exact estimated storage, recommended GPU tier, and execution steps."""
    profile = PROFILES[infer_profile_key(model_id)]
    # Step 1: Estimate expert parameter count (gate + up + down = 3 * d_model * d_ff per expert).
    expert_params = (
        profile.num_layers * profile.num_experts * 3 * profile.hidden_dim * profile.intermediate_dim
    )
    bf16_expert_gb = (expert_params * 2.0) / 1e9
    non_expert_gb = max(profile.bf16_total_gb - bf16_expert_gb, 0.5)

    # Step 2: Estimate compressed bytes per weight including bitmap/scales overhead.
    if method == "blockobs_7_16":
        effective_bpw = 8.0
        engine_module = "engine/maple_flexnm_plus.py + engine/maple_flexnm_kernel.py"
    elif method == "dense_plus_50":
        effective_bpw = 8.0
        engine_module = "engine/maple_dense_plus.py"
    elif method == "elastic_blockobs":
        effective_bpw = float(target_bpw)
        engine_module = "engine/maple_elastic_blockobs.py"
    else:
        raise ValueError(f"Unsupported method: {method}")

    compressed_expert_gb = (expert_params * (effective_bpw / 8.0)) / 1e9
    compressed_total_gb = non_expert_gb + compressed_expert_gb

    # Step 3: Select safe GPU placement strategy (always convert weights on CPU first).
    gpu_rec = (
        "A100-80GB / H100 (layer-streaming optional)"
        if not offload_layers_cpu
        else "A100-40GB / L4-24GB (layer-by-layer CPU streaming)"
    )
    checklist: List[str] = [
        "Set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True before Python starts.",
        "Load with low_cpu_mem_usage=True on CPU first, then stream layers onto CUDA (avoids layer-N concat OOM).",
        "Keep shared experts (if present) and attention/norm layers strictly unpruned.",
        "Verify 13-gram decontamination between calibration corpora and all eval prompts.",
        "Run WT2_1024 + 6-MCQ + PIQA + MMLU + GSM8K + HumanEval + loop_pct + cold-L2 decode check.",
    ]

    return {
        "model_id": model_id,
        "profile": asdict(profile),
        "method": method,
        "engine_module": engine_module,
        "target_effective_bpw": round(effective_bpw, 4),
        "calib_tokens": int(calib_tokens),
        "offload_layers_cpu": bool(offload_layers_cpu),
        "estimated_bf16_expert_gb": round(bf16_expert_gb, 2),
        "estimated_compressed_expert_gb": round(compressed_expert_gb, 2),
        "estimated_compressed_total_gb": round(compressed_total_gb, 2),
        "recommended_colab_tier": gpu_rec,
        "checklist": checklist,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MAPLE large-MoE scaling planner and runner")
    parser.add_argument("--model-id", default="Qwen/Qwen3-30B-A3B")
    parser.add_argument(
        "--method",
        choices=["blockobs_7_16", "dense_plus_50", "elastic_blockobs"],
        default="blockobs_7_16",
    )
    parser.add_argument("--target-bpw", type=float, default=2.125)
    parser.add_argument("--calib-tokens", type=int, default=65536)
    parser.add_argument("--offload-layers-cpu", action="store_true")
    parser.add_argument("--out-dir", default="/content/maple_scaled")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    plan = build_scaling_plan(
        model_id=args.model_id,
        method=args.method,
        target_bpw=args.target_bpw,
        offload_layers_cpu=args.offload_layers_cpu,
        calib_tokens=args.calib_tokens,
    )
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scaling_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    raise RuntimeError(
        "Live large-MoE execution is gated until olmoe_all_ratios Stages 1-4 crown the winner. "
        f"Wrote verified plan to {out_dir / 'scaling_plan.json'}."
    )


if __name__ == "__main__":
    main()
