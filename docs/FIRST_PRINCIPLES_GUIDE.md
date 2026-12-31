# MAPLE First-Principles Technical Guide

End-to-end engineering walkthrough of **MAPLE v2-v4** and **MAPLE-Seq** (Gram-matrix Schur-complement / Optimal Brain Damage expert pruning, closed-form sequential compensation, optional Forward-KL / ShortOPD recovery, and prune-first mixed-precision quantization), documenting exact formulas, module wiring, verified benchmarks, and design decisions.

---

## 1. Purpose, Verified Findings & Field Dictionary

### Why this rewrite exists
Legacy published `MAPLE v1` checkpoints (`Inkling-2-Mini-MAPLE-56exp-Blended`, `64exp-Work`, `Qwen4-35B-A3B-MAPLE-88exp-EN`) suffered poor real-world quality for three verified root causes:
1. **Under-calibrated profiling:** `calibration_corpus_inkling_work.txt` contained only `12,741` characters (~`3K` tokens), producing `imatrix_work.gguf` with `min_calls=1` and `r=0.348` correlation against Unsloth's 8,238-chunk matrix.
2. **Post-quantization slicing:** Experts were deleted *after* low-bit quantization, wasting roughly half of the imatrix and quantization bit budget on deleted experts.
3. **Scalar scoring blind spot:** Legacy `counts * sqrt(mean(in_sum2))` overlapped `60.54/64` (`94.5%`) with pure routing frequency and ignored both output weight norms (`||W_down||`) and pairwise expert output redundancy.

### Verified MAPLE v2 zero-healing proof (Colab L4, `thinkingmachines/Inkling-2-Mini`)
Evaluated apples-to-apples against the unpruned 128-expert teacher (`PPL = 4.2431`, `KLD = 0.0`, `Top-1 = 100.0%`) on 20 held-out 13-gram-decontaminated sequences (`10,220` tokens):
- `k=64/128` (50% pruned): `maple_v2_ridge` KLD **`0.2042`** (Top-1 `86.46%`, PPL `4.944`) vs `la_reap_hybrid` `0.2379` (`-14.2%` KLD), `freq` `0.2854` (`-28.5%`), `reap_mean` `0.3682` (`-44.5%`). Wins **`24/24` layers** on Gram error vs both `reap_mean` and `la_reap_hybrid`.
- `k=80/128` (37.5% pruned): `maple_v2_ridge` KLD **`0.1094`** (Top-1 `90.76%`, PPL `4.523`) vs `la_reap_hybrid` `0.1296` (`-15.6%`), `reap_mean` `0.1977` (`-44.7%`).
- `k=96/128` (25% pruned): `maple_v2_gram` KLD **`0.0473`** / `maple_v2_ridge` PPL **`4.319`** (`Top-1 93.73%`) vs `la_reap_hybrid` `0.0585` / `4.402` and `reap_mean` `0.1034` / `4.492`.
- Cross-pass specialization confirmed inside the 3x loop core (`L6-L17`): Pass 0 vs Pass 2 Top-32 Jaccard drops from `0.7778` (`L10`) down to `0.1852` (`L17`).

*(Stage 3 Forward-KL healing and Stage 4 prune-first GGUF downstream metrics are updated once completed and verified; never extrapolate pending numbers.)*

### Raw Field Dictionary (`inkling_stats.npz` / `LayerProfileStats`)
Known **before** pruning decision (collected from unpruned teacher forward passes):
- `gram`: `float64 [P, E, E]`. Inner products of gated expert outputs across calibration tokens for pass `p`: `G[p, e, j] = sum_t <v_{p,e}(t), v_{p,j}(t)>`, where `v_{p,e}(t) = g_{p,e}(t) * f_{p,e}(t)`.
- `counts`: `float64 [P, E]`. How many calibration tokens routed to expert `e` on pass `p`.
- `gate_sum`: `float64 [P, E]`. Sum of router weights `g_{p,e}(t)` assigned to expert `e`.
- `reap_mass`: `float64 [P, E]`. Sum of `g_{p,e}(t) * ||f_{p,e}(t)||_2` (energy-weighted REAP).
- `target_energy`: `float64 [P]`. Total squared norm of the full unpruned layer output `sum_t ||sum_e v_{p,e}(t)||_2^2 = 1^T G_p 1`.
- `norm2_sum`: `float64 [P, E]` (optional). Per-expert sum of squared gated output norms `diag(G_p)`.

Known **after** pruning decision (validation outputs only, never leaked into selection):
- `mean_kld`: Full-vocabulary Forward KL `KL(P_teacher || Q_student)` on held-out sequences. Lower is closer to the unpruned teacher.
- `top1_pct`: Fraction of held-out tokens where pruned model and unpruned teacher pick the same highest-probability next token.
- `ppl`: Held-out perplexity `exp(mean_nll)`.

---

## 2. Everyday Analogies Before Math

- **Why `Freq` and `MAPLE v1` fail:** Imagine firing half the members of a 128-person band by keeping whoever taps the hi-hat most often. You keep 12 identical percussionists and fire the only cello player because they only play on key passages.
- **Why `REAP mean` fails:** Now you keep whoever plays *loudest* whenever they play. That still misses two traps: (1) a loud instrument that plays the exact same melody as 5 other loud instruments (duplication), and (2) a quieter instrument that plays a unique note nobody else can cover.
- **Why `MAPLE v2` (Gram + OBD) wins:** Instead of grading each musician alone, you record a single **teamwork score sheet** (`G[e, j]`) showing how much every pair of musicians overlaps or cancels out on the final song. Then you remove one musician at a time, always picking the one whose removal changes the *combined sound of the whole orchestra* the least - and if two musicians overlap, removing one lets the other carry its part.
- **Why `Prune-First -> Fresh Imatrix -> Quantize` matters:** Legacy pipelines compressed all 128 musicians into MP3 quality *first*, then deleted 64 of them. `MAPLE v2` removes the 64 redundant musicians while the recording is still studio master (`BF16`), runs a fresh microphone calibration on the 64 survivors, and gives every compressed bit to the musicians who actually play.

---

## 3. Plain-English Definitions (Libraries, Constructs & Math)

- `numpy` (`FP64`): Python numerical array library. `float64` keeps 15-17 digits of precision so subtracting matrix inverses never drifts into rounding garbage.
- `torch` (`PyTorch`): GPU tensor library running neural network forward/backward passes, autograd gradients, and AdamW optimization.
- `safetensors`: Safe, memory-mappable binary format storing neural network weights without arbitrary pickle code execution.
- `NVFP4` / `MXFP8`: Low-bit packed weight formats used natively inside `thinkingmachines/Inkling-2-Mini`:
  - `NVFP4` (`L0-L19`): Two 4-bit `E2M1` floats packed inside each `uint8` byte, one `F8_E4M3` scale per 16 values, and one FP32 `amax / denominator` factor per expert.
  - `MXFP8` (`L20-L23`): 8-bit `F8_E4M3` weights with one power-of-two `2^(u8 - 127)` scale per 32 values.
- `Gram matrix` (`G`): Square symmetric table where cell `(e, j)` stores the dot product between expert `e`'s outputs and expert `j`'s outputs summed over all calibration tokens.
- `Schur complement` / `Optimal Brain Damage (OBD)`: Exact linear-algebra shortcut calculating how much total squared output error increases if you delete row/column `e` and optimally re-weight the surviving experts.
- `Ridge penalty`: Small diagonal term `lambda * I` centered around multiplier `1.0` so matrix inversion stays invertible and never shrinks orthogonal specialists.
- `Forward KL`: Measures how badly a pruned student assigns low probability where the unpruned teacher assigns high probability (`sum p * (log p - log q)`).
- `LoRA` (Low-Rank Adaptation): Adds a tiny pair of trainable matrices `B @ A` (`rank 16`) on top of frozen packed expert weights during healing, then merges `W + B @ A` cleanly into `BF16` at export with zero inference overhead.
- `llama-imatrix` / `llama-quantize` / `llama-perplexity`: Official `llama.cpp` C++/CUDA tools that measure activation importance, compress BF16 GGUF into mixed-precision 2-bit/4-bit formats, and score WikiText-2 perplexity.
- `13-gram decontamination`: Drops any calibration document sharing any 13 consecutive normalized words with HumanEval, GSM8K test, or WikiText-2 test so benchmarks remain honest.

---

## 4. End-to-End Wiring Diagram

```text
thinkingmachines/Inkling-2-Mini (NVFP4/MXFP8, 20.16 GB)
   |
   v  (1) colab_inkling_maple_v2.py --stage profile
   |      Packed GPU loader (~19.0 GB on L4 24 GB) + 13-gram-clean corpus
   |      Online [P, E, E] FP64 Gram + REAP/LA-REAP/Freq stats
   v
inkling_stats.npz (4.29 MB)
   |
   v  (2) maple_v2_solver.py  (also called in --stage ablate)
   |      Compares freq, reap_mean, reap_mass, la_reap_*, maple_v2_gram, maple_v2_ridge
   v
map_maple_v2_ridge_k64.json + ablation_results.json
   |
   v  (3) colab_inkling_distill_export.py
   |      --stage cache_teacher  -> teacher_top64_n128.pt
   |      --stage distill_export -> compact 128E -> 64E (~11.2 GB VRAM),
   |                                 joint FP32 LoRA + alpha + router + loop gates,
   |                                 merge W_bf16 (native interleaved w13_weight)
   v
export_64e_bf16/ (clean HF safetensors + config.json)
   |
   v  (4) colab_inkling_export_gguf.py
   |      convert_hf_to_gguf.py -> BF16 GGUF
   |      llama-imatrix (fresh on pruned survivors only)
   |      llama-quantize (loop-aware UD-IQ2_XXS / UD-Q2_K_XL / LA-IQ4_XS)
   |      llama-perplexity (WikiText-2 raw test)
   v
Published verified GGUFs (Hugging Face + local RTX 4050 bin_custom_sm89 checks)
```

---

## 5. File-by-File Code & Formula Walkthrough

### `E:\maple\engine\maple_v2_solver.py`
Pure NumPy FP64 solver shared by both Inkling-2-Mini (`P=1` or `P=3`) and Qwen4-35B-A3B (`P=1`):
- `build_normalized_gram`:
  - `# Step 1`: Normalizes each loop pass `G_p` by its own output energy `1^T G_p 1` when `normalize_passes=True` so late high-magnitude passes cannot drown out Pass 0.
  - `# Step 2`: Combines passes linearly using `pass_weights` (default uniform `1/P`).
  - `# Step 3`: Symmetrizes floating noise `0.5 * (G + G^T)` and adds tiny jitter `1e-12 * total_energy * I`.
- `_solve_gram_uncompensated` (`maple_v2_gram`):
  - `# Exact formula`: `delta_err(j) = G[j, j] + 2 * (G[j, :] @ 1_D)`. Deletes the expert adding the smallest squared error to dropped set `D`, then runs 2-opt swaps checking exact pair delta `(G[k,k] + 2*g_drop[k]) + (G[d,d] - 2*g_drop[d]) - 2*G[k,d]`.
- `_solve_gram_ridge_obd` (`maple_v2_ridge`):
  - `# Exact formula`: Define `H = G + lambda_eff * I` (`lambda_eff = ridge_lambda * mean(diag(G))`) and `b = G @ 1 + lambda_eff * 1`. With `inv_h = H_{S,S}^{-1}` and `alpha = inv_h @ b_S`, deleting expert `e` raises the objective by exactly `delta_J(e) = alpha_e^2 / inv_h[e, e]`.
  - Updates `inv_h` via exact rank-1 Schur-complement downdate, re-solving cleanly every 16 drops to kill FP64 drift, then applies 2-opt swap refinement over top residual-gradient candidates.
- `compute_ridge_alphas`:
  - `# Exact formula`: `alpha_S = clip(1 + (G_{S,S} + lambda_eff * I)^{-1} G_{S,D} 1, alpha_min, alpha_max)`.
  - Why centered at `1`: orthogonal specialists receive `0` adjustment instead of shrinking toward `0`.
  - Key finding: unhealed static `alpha` lowers single-layer Gram error (`0.1442 -> 0.1421` at `k=64`) yet slightly hurts end-to-end KLD (`0.2042 -> 0.2081`) because top-8 router renormalization already boosts surviving scale. Stage 3 therefore starts `learnable_alpha = 1.0` and trains it jointly under Forward KL.

### `E:\maple\engine\colab_inkling_maple_v2.py`
Packed GPU engine keeping full 128E `Inkling-2-Mini` inside `~19.0 GB` VRAM on a 24 GB Colab L4:
- `dequantize_single_expert`: matches `transformers.Inkling2LoopDequantizeExperts` bit-for-bit, decoding one expert at a time and deinterleaving `w13` rows `[gate_0, up_0, ...]` -> `[gate..., up...]`.
- `load_packed_inkling2_text_model`: builds meta-device skeleton, maps all `645` non-expert keys (asserting `unused_src=0`, `unresolved_tgt=0`, exact `attn_queries.{i}` -> `layers.{i+1}` shift, and FP32 promotion for message gates, routers, norms, queries, and convs excluding BF16 `weight_proj`), replaces experts with `PackedInkling2Experts` *before* allocating GPU memory.
- `PackedInkling2Experts.compact_to_kept`: slices packed NVFP4/MXFP8 buffers in-place to `K` surviving experts (`19.0 GB -> 11.2 GB`), uses out-of-place `index_add` when `self.training` is True (autograd-safe under gradient checkpointing), and keeps LoRA matrices in FP32 so AdamW updates never underflow in BF16.
- `MoEStatsCollector`: accumulates exact `[P, E, E]` FP64 Gram matrices online via per-token `[B, K, K]` `bmm` + `scatter_add_`.

### `E:\maple\engine\colab_inkling_distill_export.py`
Stage 3 healing + exact HF export:
- `_make_top_k_teacher_loss`: computes exact top-64 Forward KL *plus* residual tail-mass KL (`p_tail` vs `q_tail`) *plus* `0.08 * CE` anchor.
- `_export_merged_bf16_checkpoint`: merges FP32 LoRA deltas and `learnable_alpha` into FP32 weights, re-interleaves `w13_weight` back into upstream `[gate_0, up_0, ...]` order, writes exact `model.llm.*` keys matching `llama.cpp/conversion/inkling2.py`, and writes a flat `config.json` without `modelopt` tags.

### `E:\maple\engine\colab_inkling_export_gguf.py`
Stage 4 prune-first conversion & quantization:
- Uses anchored regexes (`^output\.weight$`, `^token_embd\.weight$`, `\.attn_(q|k|v|output|gate)\.weight$`, `\.ffn_gate_inp\.weight$`) so `attn_q_clip`, `ffn_down_exps.scale`, and loop controllers stay untouched in `F32`.
- Gives extra bits to Loop-Core layers `6..17` because errors there compound 3x per token.

### `E:\maple\engine\colab_qwen4_maple_v2.py`
Layer-wise streaming profiler for `Qwen4-35B-A3B` (`113.65 GB` BF16 -> `~1.65 GB` GPU working set per layer), verified on CPU via `E:\maple\tests\test_qwen4_maple_v2.py`.

---

## 6. Run Commands, Edit Cookbook & Technical FAQ

### Local unit tests (fast CPU check, ~5s)
```powershell
E:\Python312\python.exe -m pytest -v -s E:\maple\tests\test_maple_v2_solver.py E:\maple\tests\test_maple_profilers.py E:\maple\tests\test_qwen4_maple_v2.py
```

### Edit cookbook
- Change pruning sparsity: pass `--k-values 64,80,96` in `colab_inkling_maple_v2.py`.
- Change Ridge damping: pass `--ridge-lambda 1e-3` (verified stable from `1e-4` to `1e-2`).
- Adjust LoRA capacity / steps: pass `--lora-rank 16 --steps 80 --grad-accum 4` in `colab_inkling_distill_export.py`.
- Inspect `llama-quantize` bit allocations: edit `tensor_type_args_for_recipe()` in `colab_inkling_export_gguf.py`.

### Technical FAQ
- **Q: Why does MAPLE v2 beat REAP even before any distillation?**
  - REAP grades each expert independently by its average activation norm, which keeps redundant high-norm experts over complementary specialists. MAPLE v2 builds an exact FP64 Gram matrix of gated expert outputs across all loop passes and removes experts using Schur-complement Optimal Brain Damage, cutting held-out KL divergence by 44.5% vs mean REAP and 14.2% vs LA-REAP hybrid on Inkling-2-Mini at 50% sparsity (winning 24/24 layers before any gradient updates).
- **Q: Why did the earlier published models score lower on user evaluations?**
  - Two bugs compounded: the legacy profiler used a 12.7 KB calibration file with minimum 1 call per expert, and weights were sliced after quantization rather than pruning in BF16 first. Fixing calibration density alone dropped 64-expert WikiText-2 PPL from 37.39 to 11.92 and raised GSM8K from 13-22% to 76.7-90.0%. MAPLE v2 adds exact joint output error optimization, Forward-KL LoRA recovery, and post-pruning imatrix calibration.
- **Q: Why not use static Ridge scaling without training?**
  - Static Ridge scales reduce single-layer Gram error from 0.1442 to 0.1421, but end-to-end top-8 router renormalization already boosts surviving scale, nudging unhealed KL from 0.2042 to 0.2081. Ridge OBD is therefore used for subset selection, while per-expert multipliers start at 1.0 for joint optimization under end-to-end Forward KL.

## 7. Universal MAPLE v2 CLI & L2-Anchored Differentiable Block-Scale QAT
- **Why this matters (general software moat, not a tiny niche):** Competitors like `LA-REAP` only score experts heuristically, and `LA-Quant v2.0` only tunes quantization scales without better pruning. Combining all three inside ONE installable engine (`pyproject.toml` + `engine/maple_v2_cli.py`) makes MAPLE v2 competitive on every MoE family and every VRAM tier (5 GB, 8 GB, 12 GB, 24 GB+).
- **`engine/maple_v2_quant_heal.py` (plain-English analogy):** Think of rounding a photo's brightness into only 4 crayons (`2-bit`). Static quantization picks one ruler per block and freezes it, so one huge pixel crushes all 31 normal pixels. `BlockScaleQATLinear` learns a small per-block ruler tweak (`s_eff = init_scales * exp(clip(log_scale_delta))`) while keeping an L2 leash (`anchor_weight * mean(log_scale_delta^2)`) and restoring the lowest-MSE checkpoint so rounding jumps never hurt quality.
  - `# Exact formula (LSQ decoupled STE): W_hat = q_hard * s`, so `dW_hat / ds = q_hard` (zero `(W/s)*s` cancellation) and `dW_hat / dW = 1` inside `[-q_max, +q_max]`.
- **`engine/maple_v2_cli.py` copy-paste commands:**
  - `python engine/maple_v2_cli.py info`
  - `python engine/maple_v2_cli.py compare --stats logs/maple_v2_inkling/inkling_stats.npz --k-values 64,80,96`
  - `python engine/maple_v2_cli.py solve --stats logs/maple_v2_inkling/inkling_stats.npz --target-k 64 --method maple_v2_ridge --out-map out_k64.json`
  - `python engine/maple_v2_cli.py verify-map --map out_k64.json --expected-k 64 --num-experts 128`
- **Design summary:** MAPLE v2 unifies exact output-Gram pruning, Forward-KL LoRA/router recovery, and L2-anchored differentiable block-scale quantization in one installable engine across MoE architectures and GPU memory tiers.

## 8. MAPLE v3 Research Upgrades (Non-Uniform Exact DP + Zero-Cost Expert Absorption)
- **Honest literature position (2026):** `HOPE` (`arXiv:2609.18916`) showed REAP ignores off-diagonal expert cooperation; our `MAPLE v2` Gram solver already captures full FP64 off-diagonal terms. Two bigger gaps remained: uniform layer budgets (`EvoESAP`, `OMP-MoE`) and uncompensated router-substitution drift (`MoRA`).
- **`engine/maple_v3_allocator.py` (exact discrete DP water-filling):**
  - Instead of slow evolutionary search or cutting 50% from every layer equally, Dynamic Programming solves `min sum_l w_l * E_l(k_l)` subject to `sum_l k_l <= total_budget` in **0.15s** via single-trajectory Gram curves.
  - Verified on real 24-layer `Inkling-2-Mini` stats (error ratio `3.47x` between redundant `L18` and starved `L2`): equal-weight non-uniform cuts error **`-1.4%` (`k=64`) to `-7.2%` (`k=96`)**; pass-weighted cuts error **`-21.8%` (`k=64`), `-26.0%` (`k=80`), `-31.7%` (`k=96`)** at identical total expert count!
  - Command: `python engine/maple_v2_cli.py allocate --stats <stats.npz> --avg-k 64 --k-min 32 --k-max 96 --step 8 --out-map map_nonunif.json`
- **`engine/maple_v3_router_absorb.py` (zero-cost closed-form residual absorption):**
  - Masks excised experts to `-inf` so rank-`(k+1)..(2k)` fallback experts enter top-`k` identically to runtime, computes the true missing residual `r_miss = y_full - y_pruned`, and folds a trust-region-capped Ridge update `delta_W_down[s]` directly into surviving `W_down[s]`: **zero extra parameters, zero runtime latency penalty.**
- **Model pivot:** Moving primary benchmark focus off `Inkling-2-Mini` onto mainstream frontier open MoEs: **`Qwen4-35B-A3B`**, **`Qwen3-30B-A3B`**, **`Gemma-4-26B-A4B`**, and **`gpt-oss-20b`**.

## 9. MAPLE v4 Novel Co-Design: Joint `(k_l, b_l)` Byte-Budget DP + Fisher Metric + Quant-Noise Robustness
- **Why every standalone 2026 method leaves performance on the table:**
  - `EvoESAP` / `OMP-MoE` choose expert count `k_l` assuming one fixed bit-width `b`.
  - `MxMoE` / `MoPEQ` choose bit-width `b_l` assuming one fixed expert count `k`.
  - `REAP` / `HOPE` score experts using blind Euclidean L2 error (ignoring final logit KL sensitivity and ignoring which experts break worst under 2-bit rounding).
- **`engine/maple_v4_joint_optimizer.py` (exact formulas):**
  - **Joint `(k_l, b_l)` exact byte-budget knapsack DP:**
    `min sum_l w_l * (E_prune(l, k_l) + E_quant(l, k_l, b_l))` subject to `sum_l k_l * params_per_expert * (b_l / 8) <= byte_budget`.
    Redundant layers automatically pick fewer experts at higher bits (e.g., `40 @ 4-bit`); diverse layers automatically pick more experts at lower bits (e.g., `96 @ 2-bit`) at the exact same file size. Also emits ready-to-use `llama-quantize --tensor-type` flags.
  - **Fisher/KL-metric Gram matrix:** `s = sqrt(max(F, 0))`, `G_F[e, j] = sum_t <s * v_{t,e}, s * v_{t,j}>`, aligning pruning directly to final next-token KL curvature instead of raw L2.
  - **Quant-noise-aware robust selector:** `delta_J(j) = (G[j, j] + 2 * sum_{d in D} G[j, d]) - noise_weight * q_err[j]`, dropping fragile outlier experts first at ultra-low bit-widths when a smooth peer covers their direction.
- **CLI command:** `python engine/maple_v2_cli.py joint-alloc --stats <stats.npz> --budget-gb 3.82 --params-per-expert 7962624 --out-json joint_plan.json`
- **Design summary:** Rather than optimizing expert count `k_l` or bit-width `b_l` in isolation, MAPLE v4 solves both jointly inside one exact dynamic-programming knapsack weighted by downstream KL sensitivity and per-expert quantization noise.

## 10. Verified Source Audit of `awslabs/HOPE`, `EvoESAP`, `REAP` & Modern Engines (`vLLM` / `SGLang` / `TRT-LLM` / `MLX`)
- **What reading the actual upstream GitHub code revealed (`engine/maple_baselines_hope.py`):**
  1. `awslabs/HOPE` (`hope/calibrate.py`, `hope/solve.py`): stores **unsigned** `norm_prod_sums = sum(g_i * ||f_i|| * g_j * ||f_j||)` and divides by `coselect_counts[i, j]`. That drops directional sign (cannot detect cancelling experts) and overweights rare high-norm outlier pairs.
  2. When given our exact **signed total-token Gram matrix** `G`, raw `HOPE-SLSQP` + rounding loses to 2-opt polishing (`0.14441` vs `0.14420` at `k=64`; `0.08017` vs `0.08011` at `k=80`; `0.03623` vs `0.03620` at `k=96`), while our fast reverse-greedy + 2-opt (`RG+2opt`) hits the exact same optimum on **24/24 layers** cleanly.
  3. `ZongfangLiu/EvoESAP`: runs slow evolutionary search over generations using live speculative decoding and explicitly patches `vLLM` (`non_uniform/`) for variable per-layer expert counts. Our exact DP allocator finds global layer budgets in **0.14s** with zero search noise.
  4. `CerebrasResearch/reap`: explicitly added top-k router weight renormalization (`2026-03-11`) and a layer-wise observer (`2026-03-30`), confirming our streaming `colab_qwen4_maple_v2.py` design matches real frontier best practice.
- **Beyond `llama.cpp` (`engine/maple_export_hf_universal.py`):**
  - Modern serving is standardizing on `compressed-tensors` safetensors (`NVFP4`, `MXFP4`, `FP8_DYNAMIC`) across **`vLLM`**, **`SGLang`**, **`TensorRT-LLM`**, and **`MLX`**.
  - `python engine/maple_v2_cli.py export-manifest --map <map_or_joint.json> --model-id Qwen/Qwen3-30B-A3B --num-experts-orig 128 --quant-format MXFP4 --out-manifest manifest.json`
  - Emits one universal manifest protecting routers, embeddings, norms, and `lm_head` while honestly documenting uniform (`native` everywhere) vs non-uniform per-layer deployment requirements (`vLLM` wrapper, `SGLang` ragged metadata, `TRT-LLM` per-layer profile, `MLX` SwitchMLP, `llama.cpp` array patch).

## 11. Beyond a 1-File PR: Real `Qwen4-35B-A3B` Weight Check, `MAPLE-Delta`, & `ShortOPD`
- **Honest scientific finding on real `Qwen4-35B-A3B` weights (`blk.5`, `blk.20`, `blk.35`, 32 real experts):**
  - Shared-base energy is only **`3.13%` to `3.17%`**, and capturing 80% of one expert's residual variance takes rank **`87` to `97` / `256`** (`37` to `45` / `256` for 50% var). Real trained fine-grained MoEs are nearly orthogonal in weight space, so naive shared-base SVD is NOT a silver bullet (contrary to toy synthetic Gaussian demos).
  - Even at `3.15%` shared energy (under uniform-random top-4 routing sanity probe, `50%` byte budget), **`hybrid` (`keep hot experts full-rank + compress cold experts as base+deltas`)** won all 3 real layers (`0.6806`, `0.6732`, `0.6643`) vs pure merging (`0.6782`-`0.6810`), pure `base+delta` (`0.7732`-`0.7876`), and pure pruning (`0.9272`-`1.0060`). Real activation-weighted routing must still be verified on GPU.
- **Why `ShortOPD` (`engine/maple_short_opd.py`) is the real leap beyond `REAP`/`HOPE`/`EvoESAP`:**
  - Any one-shot pruning tweak (`REAP` vs `HOPE` vs `RG+2opt`) only shifts layer-local error by ~0.1-1%. Real 50% reasoning recovery requires fixing **autoregressive exposure bias** (the student seeing its own errors and falling into loops).
  - `detect_repetitive_suffix_cut()` scans backwards across ALL consecutive trailing repeats (`repeats >= max_cycles`) and keeps the first occurrence + one repeat so teacher KL actively penalizes looping without burning compute on dead tokens.
  - `compute_mixed_opd_kl_loss()` balances mode-covering Forward KL and mode-seeking Reverse KL (`T^2 * ((1 - alpha) * FKL + alpha * RKL)`).
- **Design summary:** Real `Qwen4-35B-A3B` weights share only 3.13%-3.17% common energy across experts, confirming that naive shared-base SVD does not substitute for exact pruning initialization, progressive on-policy self-distillation (`ShortOPD`), and quantization-aware block-scale recovery across `vLLM`, `SGLang`, `TRT-LLM`, and `MLX`.

## 12. Real-GPU `OLMoE-1B-7B` Proof & Zero-Training Sequential Pruning (`MAPLE-Seq`)

### Verified real-GPU results (`allenai/OLMoE-1B-7B-0125-Instruct`, 50% experts removed: `64 -> 32`)
Measured on Colab Pro `T4` High-RAM (`2.19` compute units spent) across `5,100` held-out 13-gram-decontaminated Code + Math + Prose tokens (unpruned `64E`: **`PPL 8.1922`, `0.0%` loops**):
- **One-shot (zero training):**
  - `MAPLE v2` uniform exact signed Gram: **`PPL 21.45 / KLD 1.613 / Top-1 57.4% / 0.0%` loops** (winner)
  - `REAP` mean (Cerebras ICLR 2026): `26.53 / 1.860 / 52.8% / 0.0%` loops (`MAPLE v2`: `-19.2%` PPL, `-13.3%` KLD, `+4.66 pp` Top-1)
  - `REAP` mass: `27.82 / 1.877 / 54.9%`
  - Frequency: `33.35 / 2.045 / 53.7%`
  - Faithful `awslabs/HOPE` (`arXiv:2609.18916`): `33.60 / 2.139 / 47.1%` (`MAPLE v2`: `-36.2%` PPL, `-24.6%` KLD, `+10.31 pp` Top-1)
- **Empirical DP discovery (honest ablation):**
  - Old local relative-error DP starved high-impact layers `L1-L3` down to `16` experts -> `PPL 73.78` (`30.05` guarded).
  - Single-layer downstream `dKLD` probes proved `L1-L4` are actually top-impact (`0.200-0.221`) while `L14` is lowest (`0.150`). Weighting DP by measured downstream `dKLD` dropped PPL **`73.78 -> 23.05`** (beating `REAP` `26.53` and `HOPE` `33.60`), while uniform `MAPLE v2` (`21.45`) stayed #1 and natively uniform across every serving engine.
- **Fair recovery (60 steps `OffPolicy-FKL`, `15,300` tokens, identical hyperparams):**
  - `MAPLE v2` (`1.18M` router+norm): **`PPL 13.26 / KLD 1.090 / Top-1 64.0% / 0.0%` loops**
  - `REAP` mean (`1.18M` router+norm): `14.73 / 1.203 / 61.8% / 0.0%` loops
  - `HOPE` (`1.18M` router+norm): `15.77 / 1.317 / 59.8% / 10.0%` loops
  - `MAPLE v2` (`269.6M` `trunk`, `56.7s`): **`PPL 11.90 / KLD 0.961 / Top-1 66.9% / 0.0%` loops**
  - Real-activation L0 E0 `down_proj` 2-bit block-scale QAT (`512` real tokens): MSE dropped **`-4.64%`** in 50 scale-only steps.

### Zero-training `MAPLE-Seq` line-by-line design (`engine/maple_seq_compensate.py` + `engine/colab_maple_zero_train_suite.py`)
Everyday analogy: instead of chopping all 16 teams in a factory at once and hoping the output still matches, `MAPLE-Seq` works like **`GPTQ` for MoE experts** - prune layer 0, let the surviving layer-0 workers absorb the exact missing output algebraically inside their existing `down_proj` weights (zero extra bytes, zero slower speed, zero gradient steps), feed the *real* shifted layer-0 outputs into layer 1, and repeat down the stack.

Three core pieces (all pure closed-form linear algebra):
1. **`solve_post_deletion_alpha_scales(post_gram, cross_target, config)`**
   - `# Step 1`: Collect exact `[K, K]` post-deletion Gram matrix `G_post` and cross-target vector `b_post` using TRUE post-deletion top-k routing (including promoted fallback experts).
   - `# Exact formula`: `(G_post + lam * diag(G_post)) alpha = b_post + lam * diag(G_post) * 1`, clamped to `[0.65, 1.45]`, then folded straight into `down_proj[e] *= alpha_e`.
2. **`solve_down_proj_gauss_seidel_updates(down_proj_weights, gated_mid_activations, token_indices_per_expert, initial_residuals, config)`**
   - `# Step 1`: Compute initial layer residual `R = y_target - y_pruned` (either `local` 64E output on drifted student inputs, or `align` cross-layer teacher-residual target `h_{l+1}^{teacher} - after_attn_l^{student}`).
   - `# Step 2`: For each active surviving expert (skipping experts with `< 16` tokens so matrices never overfit), build damped normal equations `H_e = Z_e^T Z_e + (matrix_ridge_frac * mean_diag(H_e)) * I`.
   - `# Exact formula`: `dW_e^T = H_e^{-1} (Z_e^T R[tok_e])`, scaled by `damping` (`0.70`) and capped at `0.50 * ||W_e||_F`.
   - `# Step 3`: Add `dW_e` to `W_down[e]` and immediately subtract `Z_e @ dW_e^T` from `R` (Gauss-Seidel coupling) so co-activated experts share the missing signal without `top_k=8` overshoot.
3. **`find_dropped_expert_twins(full_gram, keep_indices)`**
   - Maps each dropped expert to its highest cosine-similarity kept twin in the exact Gram matrix for optional twin-merge-before-solve ablations (`maple_seq_twin_gs`).

### Multi-corpus & published zero-shot benchmark results (`logs/olmoe_zero_train/`, `colab_maple_zero_train_focused.py`)
Evaluated on `allenai/OLMoE-1B-7B-0125-Instruct` (`64 -> 32` experts, zero gradient steps, zero extra parameters) across 3 separate 13-gram-decontaminated corpora (`mixed`, `code`, `prose`), WikiText-2 `test` PPL (`10,240` tokens), separate Code / Math / Prose PPL + KLD + Top-1, and 6 zero-shot MCQ tasks (`ARC-Easy`, `ARC-Challenge`, `HellaSwag`, `WinoGrande`, `OpenBookQA`, `BoolQ`; unpruned ceiling `WT2 17.18 | code 2.80 | math 12.47 | prose 13.64 | MCQ 61.89%`):
- **`mixed` corpus:** `MAPLE-Seq` align + `alpha` (`a=0.65`) hit **`domPPL 16.96 | KLD 0.9587 | Top-1 69.80% | MCQ 50.80%`**; wide `alpha` (`a=0.53`) hit **`WT2 42.90 | Top-1 70.25% | MCQ 51.28%`**, outperforming raw `REAP` (`70.73 / 1.6417 / 55.63% / 44.25%`), `REAP+alpha` (`44.12 / 1.1544 / 65.30% / 49.36%`), `REAP+seq_align+alpha` (`44.96 / 1.2096 / 64.24% / 47.39%`), raw `awslabs/HOPE` (`81.77 / 1.8827 / 51.67% / 45.50%`), and `HOPE+alpha` (`50.90 / 1.2992 / 62.60% / 51.95%` MCQ).
- **`code`-only corpus:** `MAPLE-Seq` reached **`code PPL 2.94-2.97`** (`92.2%-92.8%` Top-1 vs unpruned `2.80`) and **`MCQ 47.80%`**, vs `REAP+alpha` (`3.20 / 89.0% / 42.53%`) and `HOPE+alpha` (`3.20 / 88.0% / 45.75%`).
- **`prose`-only corpus:** `MAPLE-Seq` reached **`WT2 35.20 | prose PPL 25.88`** (`Top-1 51.6%-54.0%`), vs `REAP+alpha` (`36.59 / 27.93 / 51.5%`) and `HOPE+alpha` (`45.27 / 31.17 / 50.5%`).
- **Key mechanism (`a = 0.52-0.65`):** Removing half the experts in `norm_topk_prob=False` softmax-then-top-k models inflates surviving top-8 gate weights ~1.5x-1.9x. Folding closed-form scalar `alpha_e` into `down_proj` corrects that scale mismatch and rebalances co-activated survivors with zero overfitting. Full-matrix Ridge (`matrix_ridge=0.10`) memorized calibration text (`97.2%` cal drop -> `WT2 110.8`); heavy Ridge (`25.0`) improved specialized `code`/`prose` Top-1 while hurting `mixed` math; twin-merge (`sim > 0.15`) tied `alpha_wide` identically. Single-domain calibration specializes sharply, so balanced `mixed` calibration should be used for general-purpose models.
- **Design summary:** MAPLE-Seq applies GPTQ-style sequential layer-by-layer pruning with cross-layer teacher alignment and closed-form post-deletion `alpha_e` scaling folded directly into surviving `down_proj` weights (zero extra parameters, zero runtime overhead, zero training epochs), validated across three separate calibration corpora and six zero-shot MCQ benchmarks.


---

## 13. Sub-4-Bit MoE Compression (`MAPLE-FlexBit`, `MAPLE-LDLQ-VQ`, `MAPLE-FlexVQ` & `VQ4D-256` CUDA Kernel)

### Everyday Analogy
- **Why scalar quantization hits a wall at 2 bits:** Imagine rounding every number in a spreadsheet to only 4 possible evenly spaced ticks (`INT2`). If one giant outlier number sits at `10.0` while normal numbers sit around `0.2`, all the normal numbers get crushed onto the same tick.
- **Randomized Hadamard Transform (`RHT`):** Before rounding, multiply by random `+1/-1` signs and run a fast Walsh-Hadamard mix (`FWHT(x * signs)`). That spreads any single spike evenly across all coordinates so the numbers look like a smooth bell curve (`N(0, 1)`) with zero extra storage bytes beyond one fixed seed.
- **Vector Quantization (`VQ4D-256`, `VQ2D-64`):** Instead of rounding 1 number at a time to 4 ticks, group 4 numbers together into a 4D point and snap to the nearest of `256` pre-built bell-curve landmarks (`1 uint8` byte per 4 weights = `2.0 bpw` payload + `0.25 bpw` FP16 scale = `2.250 bpw`). Zero-mean antipodal symmetry (`c` paired with `-c`) prevents bias drift across 16 layers.
- **Block-LDLQ (`Schur complement` error feedback):** Whenever you round 4 weights at once, measure the exact rounding error `W_J - Q_J`, solve `U_JJ^T E_J = W_J - Q_J` (`upper=False`), and subtract `U_JK^T E_J` from the remaining weights so later columns cancel out the mistake.
- **Hub-Robust `FlexBit` / `FlexVQ`:** Never drop whole experts (`0` drops) and never let one early-layer super-hub expert starve its 63 siblings: normalize each layer's error curve by its drop energy and clip hub weight to `[0.25, 4.0]^0.5`, then upgrade only the most sensitive experts (`VQ4D-256 -> VQ2D-64 -> INT4`).

### Module Wiring & Exact Formulas
1. **`engine/maple_spqr_moe.py`:** Extracts top `0.5%-1.0%` Hessian-weighted outliers `(w - q)^2 / diag(H_inv)` into FP16 before `FWHT + g^2-GPTQ`, and restores them via **additive `+=` CSR residual** (`flat[out_idx] += w_fp16_flat[out_idx]`) so rotated error feedback is preserved (`prompt_loop` `25% -> 0%`).
2. **`engine/maple_flexbit_spq.py`:** `normalize_hub_robust_curves` + `FLEXBIT_SAFE_STATES` (`>= INT3`, `0` drops) + `use_smooth_swiglu=True` + `apply_row_rescale=False` (`flexbit_safe_smooth_3_55bpw`: `WT2_1024=12.60`, `MMLU=54.39%`, `0.0%` loops; `3.80bpw`: `WT2=12.49`, `KLD=0.1425`, `GSM8K=62.5%`, `HumanEval=53.33%`).
3. **`engine/maple_ldlq_vq.py`:** `apply_rht_last_dim` -> `fit_group_vq_scales` (2-step Hessian-weighted RMS) -> `apply_ldlq_vq_batched` (`solve_triangular(u_diag.transpose(1, 2), diff_col, upper=False)`). Verified `ldlq_vq4d_256_rht` (`2.250 bpw`: `WT2=16.90` vs `24.19` plain INT2, `2x GSM8K`) and `ldlq_vq2d_64_rht` (`3.250 bpw`: `HumanEval=56.67%` matching unpruned FP16).
4. **`engine/maple_flexvq.py`:** Hub-robust zero-drop knapsack over `(VQ4D-256 2.25b, VQ2D-64 3.25b, INT4 4.31b)` with `SmoothSwiGLU=True` and `row_rescale=False` (`flexvq_2_75bpw`: `WT2=14.31`, `HE=43.33%` matching `FP8` at 1/3 bytes; `flexvq_3_00bpw`: `6-MCQ=62.25%` above unpruned).
5. **`engine/maple_vq_pack.py` & `engine/maple_vq_cuda_kernel.py`:** Bit-exact `uint8` packer (`VQ4D-256`: `2.250 bpw` = `7.1111x`; `VQ2D-64`: 3 bytes per 8 weights = `3.250 bpw` = `4.92x`) and fused coalesced 128-byte-warp CUDA GEMV kernel (`1.3935x` on `1024x2048`, `1.2803x` on `2048x1024`, `1.0255x` on `2048x2048` vs dense cuBLAS FP16 on `Tesla T4`).

### `Say out loud:` Q&A Quick Defense
- **Q: Why did vector quantization (`2.25 bpw`) beat scalar `INT2` (`2.28 bpw`) by `1.8x-2.3x`?**
  - *Say out loud:* "Scalar 2-bit rounds each weight alone onto 4 rigid ticks. After a zero-byte Hadamard rotation turns weights into smooth bell-curve coordinates, 4D vector quantization packs 4 weights into 1 byte using 256 shared bell-curve landmarks, cutting quantization error by 30-36% KLD and doubling GSM8K math accuracy at fewer bits."
- **Q: Are your `2.25 bpw` numbers only simulated, or do you have real packed bytes and CUDA speedups?**
  - *Say out loud:* "Model-level PPL and accuracy sweeps use simulated dequantization for rapid iteration, and we verified the exact physical byte layout in `maple_vq_pack.py` (`7.11x` smaller) plus a fused CUDA GEMV kernel (`maple_vq_cuda_kernel.py`) that runs `1.03x-1.39x` faster than dense FP16 cuBLAS on a Tesla T4."
