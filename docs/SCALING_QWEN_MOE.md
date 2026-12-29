# Scaling MAPLE from OLMoE-1B-7B to Qwen3-30B-A3B / Qwen4-35B-A3B

This document lists the exact architecture mapping, hardware memory plan, calibration budget, and execution checklist to scale the winning MAPLE methods straight from `allenai/OLMoE-1B-7B-0125-Instruct` to large sparse MoE models (`Qwen/Qwen3-30B-A3B` and `Qwen/Qwen4-35B-A3B` class models).

## 1. Architecture Mapping

| Property | OLMoE-1B-7B | Qwen3-30B-A3B | Qwen4-35B-A3B (target class) |
| --- | --- | --- | --- |
| Layers | 16 | 48 | 40 to 48 |
| Routed experts per layer | 64 | 128 | 128 to 256 |
| Active experts (`top_k`) | 8 | 8 | 8 |
| Hidden dim (`d_model`) | 2048 | 2048 | 2048 to 2560 |
| Expert intermediate dim (`d_ff`) | 1024 | 768 | 768 to 1024 |
| Shared expert | None | None | Optional (keep unpruned) |
| FP16/BF16 weights footprint | ~13.8 GB | ~61 GB | ~70 GB |
| 50% compressed footprint (`7:16` or `64E`) | ~6.9 GB | ~30.5 GB | ~35 GB |
| `4.25 bpw` / `2.125 bpw` INT4 footprint | ~1.9 to 3.7 GB | ~8.5 to 17 GB | ~9.5 to 19 GB |

## 2. Runtime Requirements (Google Colab Pro - Max Compute First)

1. Always request the strongest available Colab Pro GPU first:
   - `A100 --high-mem` (80 GB VRAM) or `H100` (80 GB VRAM) fits `Qwen3-30B-A3B` BF16 directly in GPU RAM with headroom for calibration activations.
   - If only `A100` (40 GB) is available, keep inactive layers on CPU RAM (`--offload-layers-cpu`) and stream one layer at a time onto GPU during calibration and compression (zero accuracy loss, small CPU-PCIe copy cost).
2. Always convert Hugging Face `transformers 5.24.1` MoE weights on CPU before `.to(device)` (learned directly from the OLMoE `layer 15 gate_up_proj` GPU conversion OOM fix in commit `855d470`).
3. Always set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
4. Launch runs >5 minutes detached with `nohup ... > log 2>&1 & echo $! > pid` and monitor every 8 minutes while downloading JSON outputs continuously.

## 3. Winning Pipeline Selection Matrix

Choose the method strictly based on the deployment engine once `olmoe_all_ratios` completes:

- **Stock engines (`llama.cpp`, `vLLM`, `MLX`, unmodified kernels)**:
  - Use `MAPLE-Dense++` (`engine/maple_dense_plus.py`): non-uniform cross-layer expert budget (`FlexE`) + closed-form `alpha_e` refit folded directly into `down_proj.weight` (zero extra bytes).
- **Custom sparse FP16 decode (`50.0%` exact VRAM, `7:16` bitmap)**:
  - Use `MAPLE-BlockOBS-7x7` (`engine/maple_flexnm_plus.py`) packed via `engine/maple_flexnm_kernel.py` (`uint4` v2 multi-row ILP CUDA kernel).
- **Ultra-low-bit co-design (`2.0 - 4.25 bpw` exact total bytes)**:
  - Use `MAPLE-Elastic-BlockOBS` (`engine/maple_elastic_blockobs.py`): per-expert variable `n_e:16` knapsack + intra-block OBS + `RowRescale` + group-64 `INT4/INT3`.

## 4. Verification Gates Before Promoting Any Large Model

1. Exact byte accounting check (`weights + 1-bit bitmap + group-64 FP16 scales`), printed per layer and total.
2. Zero-overlap 13-gram decontamination between calibration corpora (code, math, prose mix) and all eval prompts.
3. Full eval battery: `WT2_1024`, 6-MCQ suite, `PIQA`, `MMLU`, `GSM8K` CoT, `HumanEval` Pass@1, and repetition-loop rate (`loop_pct`).
4. Cold-L2 multi-layer decode latency check (`benchmark_flexnm_v2_cuda` with `bank_size >= 8`) verifying real HBM speedup over dense BF16/FP16.
5. Export check: verify the saved checkpoint loads cleanly in a fresh Python process with zero shape/conversion errors.

## 5. Quick Start Commands

```bash
# Dry-run planner (safe on laptop CPU, zero GPU needed):
python engine/maple_scale_qwen_moe.py --model-id Qwen/Qwen3-30B-A3B --method blockobs_7_16 --dry-run

# Full detached Colab A100/H100 run (once Stage 1-4 winners are locked):
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nohup python3 -u engine/maple_scale_qwen_moe.py \
  --model-id Qwen/Qwen3-30B-A3B \
  --method elastic_blockobs \
  --target-bpw 2.125 \
  --offload-layers-cpu \
  --out-dir /content/maple_qwen3_30b \
  > /content/maple_qwen3_30b.log 2>&1 & echo $! > /content/maple_qwen3_30b.pid
```
