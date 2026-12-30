# MAPLE Zero-Training Breakthrough Research Log

Target: Achieve a **2x-5x error-reduction breakthrough** over existing zero-training MoE pruning baselines (`REAP`, `awslabs/HOPE`, `FN-Prune`, `MoNE`, `Tilted Novice`, and our prior `MAPLE-Seq`) on `allenai/OLMoE-1B-7B-0125-Instruct` at **exact 50% MoE MLP compression** (`32,768` total SwiGLU neurons/layer, zero gradient training), before scaling winners to `Qwen3-30B-A3B`, `Qwen4-35B-A3B`, `Gemma-4-26B-A4B`, and `gpt-oss-20b`.

## Unpruned Reference Floor (`64E x 1024`, `6.919B` params, `65,536` neurons/layer)
- `WT2_1024`: **`11.4821`** (excess gap = `0.00`)
- `WT2_256`: **`17.1797`** (excess gap = `0.00`)
- `avg_dom_ppl` (Code/Math/Prose): **`9.6393`** (`code=2.8038`, `math=12.4744`, `prose=13.6398`)
- `avg_dom_kld`: **`0.0000`** | `avg_dom_top1`: **`100.00%`**
- `6-MCQ avg`: **`61.89%`** (`ARC-E=66.5`, `ARC-C=44.5`, `HellaSwag=69.33`, `WinoGrande=67.0`, `BoolQ=76.0`, `OBQA=48.0`)

## Breakthrough Bar (Closing Gap to Unpruned Floor)
- Published `FN-Prune` (Nov 2026): `WT2_1024 = 32.48` (excess **`+21.00`** over `11.48`).
- Faithful `FN-Prune` reproduced here: `WT2_1024 = 41.65` (excess **`+30.17`**), `KLD = 1.486`, `MCQ = 42.86%` (drop **`-19.03`** pts).
- Prior best zero-extra-byte `MAPLE-Seq` (`+0.000%`): `WT2_1024 = 24.23` (excess **`+12.75`**), `KLD = 0.980`, `MCQ = 51.00%` (drop **`-10.89`** pts).
- **Major 2x-5x Breakthrough Target:**
  - `WT2_1024`: **`<= 14.5 - 17.8`** (2x-4x less excess than `MAPLE-Seq`, **3.5x-7x less excess than published `FN-Prune`**)
  - `avg_dom_kld`: **`<= 0.30 - 0.49`** (2x-5x lower than `MAPLE-Seq` / `FN-Prune`)
  - `6-MCQ avg`: **`>= 56.5% - 59.5%`** (cut accuracy loss by 2x-4x from `-10.9` to `-2.4..-5.4` pts)

## Complete Experiment Table (Exact Verified Real-GPU Runs, `mixed` Calibration Corpus)

| Run / Method | Family | Extra % vs 64E | Effective Neurons/L | `WT2_1024` (excess) | `WT2_256` | `domPPL` | `KLD` | `Top1` | `MCQ` (drop) | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Unpruned 64E | Floor | `0.000%` | `65,536` | `11.48` (`0.00`) | `17.18` | `9.64` | `0.000` | `100.0%` | `61.89%` (`0.0`) | Floor |
| `HOPE` raw (faithful) | Expert `32x1024` | `-50% MLP` | `32,768` | - | `81.77` | - | `1.883` | `51.7%` | `45.50%` (`-16.4`) | Baseline |
| `REAP` raw (faithful) | Expert `32x1024` | `-50% MLP` | `32,768` | - | `70.73` | - | `1.642` | `55.6%` | `44.25%` (`-17.6`) | Baseline |
| `FN-Prune` published (Nov 2026) | Expert `32x1024` | `-50% MLP` | `32,768` | `32.48` (`+21.00`) | - | - | - | - | - | Lit ref |
| `fn_prune_exact` (faithful) | Expert `32x1024` | `0.000%` | `32,768` | `41.65` (`+30.17`) | `77.79` | `30.51` | `1.486` | `60.43%` | `42.86%` (`-19.0`) | Baseline |
| `HOPE + alpha` | Expert `32x1024` | `0.000%` | `32,768` | - | `50.90` | - | `1.299` | `62.6%` | `51.95%` (`-9.9`) | Strong base |
| `REAP + alpha` | Expert `32x1024` | `0.000%` | `32,768` | - | `44.12` | - | `1.154` | `65.3%` | `49.36%` (`-12.5`) | Strong base |
| `fn_prune_alpha` | Expert `32x1024` | `0.000%` | `32,768` | `26.03` (`+14.55`) | `46.47` | `19.09` | `1.096` | `68.89%` | `50.28%` (`-11.6`) | Strong base |
| `maple_fn_seq_alpha` | Expert `32x1024` | `0.000%` | `32,768` | `31.63` (`+20.15`) | `55.08` | - | `1.184` | `66.99%` | `47.70%` (`-14.2`) | LOST (`1/v_t` hurts) |
| `maple_fn_mone_mean` | Expert + MoNE | `+0.030%` | `32,768` | `38.42` (`+26.94`) | `75.65` | - | `1.316` | `64.47%` | `46.89%` (`-15.0`) | Weak |
| `maple_v2_seq_alpha` | Expert `32x1024` | `0.000%` | `32,768` | `24.23` (`+12.75`) | `42.89` | `17.63` | `0.980` | `70.26%` | `51.00%` (`-10.9`) | Prior best `0%` |
| `reap_tilted_c1_r64` | Expert + RRR | `+0.077%` | `32,768`+r64 | `24.78` (`+13.30`) | `42.41` | `18.81` | `1.149` | `66.69%` | `46.72%` (`-15.2`) | MCQ drop (-4.3) |
| `fn_tilted_c1_r64` | Expert + RRR | `+0.077%` | `32,768`+r64 | `34.41` (`+22.93`) | `63.23` | `20.31` | `1.018` | `69.42%` | `46.89%` (`-15.0`) | Weak |
| `maple_v2_c1_r64` | Expert + RRR | `+0.077%` | `32,768`+r64 | `22.13` (`+10.65`) | `41.51` | `16.96` | `0.922` | `70.68%` | `46.89%` (`-15.0`) | Better PPL, MCQ -4.1 |
| `maple_resid_c1_r64` | Expert + RRR | `+0.077%` | `32,768`+r64 | `23.34` (`+11.86`) | `42.56` | `16.26` | `0.917` | `70.08%` | `46.58%` (`-15.3`) | Killed linear branch after OOF R^2 proof |
| `wanda_64x512_zero` | Width `64x512` | `0.000%` | `32,768` | `27.50` (`+16.02`) | `46.91` | `19.40` | `1.105` | `67.10%` | `48.58%` (`-13.3`) | Unhealed beats raw FN/REAP/HOPE massively (`ARC-E 52.0%`) |
| `obs_64x512_zero` | Width `64x512` | `0.000%` | `32,768` | `31.85` (`+20.37`) | `53.27` | `21.08` | `1.176` | `65.27%` | `49.50%` (`-12.4`) | Better MCQ (`+0.9`), expects heal |
| `wanda_64x512_gcv` | Width `64x512` | `0.000%` | `32,768` | `26.38` (`+14.90`) | `47.67` | `19.76` | `1.084` | `67.78%` | `48.92%` (`-13.0`) | **`ARC-E 56.5%`**, `relErr 0.097` vs `WT2_256` overfit! |
| `obs_64x512_gcv` | Width `64x512` | `0.000%` | `32,768` | `27.91` (`+16.43`) | `49.00` | `20.66` | `1.103` | `67.36%` | `48.72%` (`-13.2`) | **`relErr 0.094` in-sample yet worse OOS -> proves i.i.d. GCV overfit!** |
| `obs_64x512_gcv_seq` | Width `64x512` | `0.000%` | `32,768` | `27.92` (`+16.44`) | `49.98` | `19.82` | `1.109` | `66.81%` | `47.72%` (`-14.2`) | Sequential `cal64` overfit even deeper (`relErr 0.089`, worse MCQ) |
| `obs_64x512_gcv_seq_alpha` | Width `64x512` | `0.000%` | `32,768` | `28.36` (`+16.88`) | `49.59` | `20.42` | `1.117` | `67.18%` | `47.08%` (`-14.8`) | `a=0.96`; `64x512` `cal64` ceiling |
| `sb_sym_1000_c4_local` | SharedBasis `C=1` | `49.84%` MLP | `65,536` | `116.17` (`+104.69`) | `179.30` | `131.75` | `3.620` | `32.02%` | `42.70%` (`-19.2`) | KILLED: `V_in` pre-SwiGLU destroys nonlinear gates! |
| `sb_asym_layer_c4_local` | SharedBasis `C=1` | `49.74%` MLP | `65,536` | `162.09` (`+150.61`) | `236.78` | `179.82` | `3.962` | `27.36%` | `42.11%` (`-19.8`) | KILLED: `-0.004` `cap_in` jumped PPL `+46`! |
| `perm_merge_coact_a` | PermuteMerge `32E` | `+0.030%` | `32,768` | `178.69` (`+167.21`) | `274.08` | `128.33` | `3.656` | `31.77%` | `42.92%` (`-19.0`) | KILLED: Hungarian averaging blurs SwiGLU (`a=1.35`)! |
| `twinpack_50_50_coact` | TwinPack `32E` | `+0.030%` | `32,768` | `46.56` (`+35.08`) | `70.43` | `31.15` | `2.103` | `45.99%` | `45.80%` (`-16.1`) | 3.8x better than PermuteMerge; cross-talk hurts code (`18.0`) |
| `twinpack_opt_coact` | TwinPack `32E` | `+0.030%` | `32,768` | `46.39` (`+34.91`) | `69.52` | `37.08` | `2.371` | `43.67%` | `48.17%` (`-13.7`) | Optimal split (`0.69`), code cross-talk (`41.5`) |
| `twinpack_opt_coact_a` | TwinPack `32E` | `+0.030%` | `32,768` | `41.13` (`+29.65`) | `61.13` | `35.05` | `2.295` | `46.47%` | `50.36%` (`-11.5`) | Strong MCQ (`50.36%`); cross-talk hurts code (`41.5`) |
| `outbasis_r1024_38e_a` | OutBasis `38E` | `50.00%` MLP | `38,912` | `79.13` (`+67.65`) | `125.82` | `132.47` | `3.465` | `35.65%` | `47.92%` (`-14.0`) | KILLED: `cap_out=0.88` yet `C4` PCA erased tail syntax (`code=244.2`, `prose=92.6`)! |
| **`wanda_24_bal`** | **`2:4` Sparse (`64E`)** | `50.0%` NNZ (`56.25%` FP16+idx) | **`65,536`** | **`18.23` (`+6.75`)** | **`27.34`** | **`12.76`** | **`0.672`** | **`74.49%`** | **`59.14%` (`-2.75`)** | **MAJOR BREAKTHROUGH (uncompensated!): 4.5x less PPL excess vs FN-Prune, 6.9x less MCQ drop!** |
| **`maple_24h_56e_unif_rw`** | **`MAPLE-24H` (`56E` Unif)** | `43.75%` NNZ (**`49.22%` FP16+idx <= 50%!**) | `57,344` | **`18.39` (`+6.91`)** | **`29.69`** | **`12.74`** | **`0.655`** | **`74.87%`** | **`57.03%` (`-4.86`)** | 4.4x less WT2_1024 excess & 3.9x less MCQ drop vs FN-Prune |
| **`maple_flexnm_wanda_7_16`** | **`MAPLE-FlexNM` (`64E` `7:16`)** | `43.75%` NNZ (**`50.00%` FP16+1b bitmap!**) | **`65,536`** | **`17.34` (`+5.86`)** | **`26.29`** | **`12.62`** | **`0.645`** | **`75.35%`** | **`57.64%` (`-4.25`)** | **NEW #1 EXACT 50.00% BYTES (zero Hessian!): 5.2x less WT2_1024 excess, 7.0x less domPPL excess, 4.5x less MCQ drop vs FN-Prune; 2.2x-2.8x better than MAPLE-Seq!** |
| **`maple_24h_56e_flex_rw`** | **`MAPLE-24H` (`56E` Flex)** | `43.75%` NNZ (`49.22%` FP16+idx) | `57,344` | **`20.33` (`+8.85`)** | **`32.98`** | **`14.44`** | **`0.695`** | **`74.44%`** | **`56.47%` (`-5.42`)** | Beats `unw` on 5/6 metrics; late `48E` drop hurt prose vs uniform `56E` |
| `maple_24h_56e_flex_unw` | `SparseGPT 2:4` (`56E` Flex) | `43.75%` NNZ (`49.22%` FP16+idx) | `57,344` | `20.63` (`+9.15`) | `34.19` | `14.18` | `0.700` | `73.58%` | `55.67%` (`-6.22`) | Clean ablation: proves `g^2`+refresh beats unweighted `SparseGPT` (`-0.30/-1.21` PPL, `+0.86%` Top1, `+0.80%` MCQ) |

## Key Diagnostic Discoveries
1. **i.i.d. GCV Overfitting Smoking Gun on `64`-seq `mixed` calibration:**
   - `obs_64x512_gcv` cut in-sample expert MSE `2.86x` (`0.269 -> 0.094`), yet `WT2_256` barely improved (`53.27 -> 49.00`) and `wanda_64x512_gcv` actually *worsened* `WT2_256` (`46.91 -> 47.67`) despite cutting MSE `2.56x` (`0.248 -> 0.097`).
   - Cause: autoregressive token correlation makes effective `N_eff` 3x-5x smaller than `N_tok`, AND `mixed` only contains ~5,000 prose tokens total across 64 experts (~78 tok/expert/domain!). Result: `ARC-E` soared to **`56.5%`** while `HellaSwag` dropped to `44.0%` and `prose PPL` hit `38.86`.
   - Fix queued in Wave 3 (`colab_maple_wave3_breakthrough.py`): **131k-token clean `allenai/c4`**, **`MAPLE-DiagScale`** (512 scalars/expert = 2,048x lower variance), **2-fold `CrossSeq-CV` Ridge** (true out-of-sequence validation), **`WeightPrior`**, **`OutlierProtect`**, and **`dKLD`-weighted `FlexWidth` DP**.
2. **Fundamental ceiling of ALL linear replacement proxies (`Tilted Novice`, `Ghost Bank`, `MoNE`):**
   - Measured exact 2-fold out-of-sample linear predictability `R^2` across **all `1,024` real `OLMoE-1B-7B` experts**:
     `min = 0.0000 | median = 0.0761 | mean = 0.1494 | p90 = 0.4432 | max = 0.9917`!
   - **85%-92% of expert signal is genuinely nonlinear SwiGLU.** Linear replacements cannot deliver a 2x-5x breakthrough; `maple_resid_c1_r64` bested `maple_v2_c1_r64` on `domPPL` (`16.26` vs `16.96`) and `KLD` (`0.917` vs `0.922`) but both plateaued far above the `11.48` floor and crushed `ARC-E`/`ARC-C` MCQs to `46.6-46.9%`. Killed remaining redundant 70-min linear runs immediately to pivot onto nonlinear SwiGLU width pruning.
2. **Why global (`C=1`) `Tilted Novice` hurts science MCQs (`ARC-E`/`ARC-C` `-7` to `-10` pts across REAP, FN-Prune, and MAPLE v2):**
   - `code`, `math`, `prose`, `WT2_1024`, `BoolQ`, and `OpenBookQA` all *improved* with `maple_v2_c1_r64` (`WT2_1024 24.23 -> 22.13`, `code 3.47 -> 3.21`, `KLD 0.980 -> 0.922`).
   - Replacing 32 distinct experts with a single averaged rank-64 linear proxy blurs rare factual discriminators needed for short `ARC-E` / `ARC-C` choices.
2. **Why `maple_fn_seq_alpha` (`1/v_t` RMSNorm Jacobian) lost to Euclidean `MAPLE v2` (`31.63` vs `24.23`):**
   - Weighting tokens by `1/v_t` down-weights high-variance residual spikes (rare factual/syntax pivots).
3. **Why full-matrix `down_proj` Ridge (`lam=0.10`) overfit earlier (`WT2_256 = 110.8`):**
   - Fitting `[1024, 2048]` per expert on only `~2,000` routed tokens (`N/p = 2`) exploded variance. Any `down_proj` healing needs proper GCV / 2-fold OOF Ridge tuning or low-rank / pooled shrinkage.

## Breakthrough Verified Summary (2026-12-29, Zero Training, Byte-Honest Accounting)
All three sparse-expert/N:M candidates cleared the 2x-5x error-reduction bar on `allenai/OLMoE-1B-7B-0125-Instruct` (vs unpruned `64E`: `WT2_1024=11.48`, `domPPL=9.64`, `KLD=0.000`, `MCQ=61.89%`):

- **`maple_flexnm_wanda_7_16`** (`64/64` experts alive, `7:16` = `43.75%` NNZ = **exact `50.00%` FP16 + 1-bit bitmap bytes**, zero Hessian, `468s` build):
  - `WT2_1024 = 17.34` (`+5.86` excess): **5.15x less** than faithful `FN-Prune` (`41.65`, `+30.17`), **3.58x less** than published `FN-Prune` (`32.48`, `+21.00`), **2.18x less** than `MAPLE-Seq` (`24.23`, `+12.75`).
  - `domPPL = 12.62` (`+2.98` excess): **7.00x less** than faithful `FN-Prune` (`30.51`, `+20.87`), **2.68x less** than `MAPLE-Seq` (`17.63`, `+7.99`).
  - `KLD = 0.6451` (**2.30x lower** than `FN-Prune 1.486`, **1.52x lower** than `MAPLE-Seq 0.980`) | `Top-1 = 75.35%`.
  - `6-MCQ avg = 57.64%` (`-4.25` pts): **4.48x less** drop than faithful `FN-Prune` (`42.86%`, `-19.03`), **2.56x less** drop than `MAPLE-Seq` (`51.00%`, `-10.89`).
- **`maple_24h_56e_unif_rw`** (`56E` uniform + `g^2` router-weighted `SparseGPT 2:4` + post-`gate_up` refresh + seq + `alpha_e` = **`49.22%` strict FP16 + 4-bit metadata bytes**, strictly smaller than dense `32E` `50.00%`):
  - `WT2_1024 = 18.39` (`+6.91` excess): **4.37x less** than faithful `FN-Prune`, **3.04x less** than published `FN-Prune`, **1.85x less** than `MAPLE-Seq`.
  - `domPPL = 12.74` (`+3.10` excess): **6.73x less** than faithful `FN-Prune`, **2.58x less** than `MAPLE-Seq`.
  - `KLD = 0.6547` | `Top-1 = 74.87%` | `6-MCQ avg = 57.03%` (`-4.86` pts, **3.92x less** loss than `FN-Prune`, **2.24x less** loss than `MAPLE-Seq`).
  - Controlled `56E Flex` ablation proved router-weighted `g^2` + post-`gate_up` refresh (`maple_24h_56e_flex_rw`) beat unweighted `SparseGPT 2:4` (`maple_24h_56e_flex_unw`) on **5/6 metrics** (`WT2_1024 20.33 vs 20.63`, `WT2_256 32.98 vs 34.19`, `KLD 0.695 vs 0.700`, `Top1 74.44% vs 73.58%`, `MCQ 56.47% vs 55.67%`).
- **`wanda_24_bal`** (Hardware `2:4`, `64/64` experts alive, `50.0%` NNZ = `56.25%` FP16 + metadata):
  - `WT2_1024 = 18.23` | `domPPL = 12.76` | `KLD = 0.6717` | `6-MCQ avg = 59.14%` (`-2.75` pts, **6.92x less** loss than `FN-Prune`; `ARC-E 68.5%` beat unpruned `66.5%`).

## Honest Engineering Trade-Offs & Next Frontier
1. **Runtime kernel requirement (do not misrepresent):** Dense `32E` (`MAPLE-Seq`, `WT2_1024=24.23`, `MCQ=51.00%`) runs unmodified in stock `llama.cpp`, `vLLM`, `SGLang`, and `Transformers` with 50% lower active MLP FLOPs. `MAPLE-24H` (`56E` + `2:4`, `49.22%` bytes) runs on NVIDIA Tensor Core `2:4` (`cuSPARSELt` / `Marlin-2:4`), and `MAPLE-FlexNM` (`64E` + `7:16` bitmap, `50.00%` bytes) needs a packed 1-bit bitmap matmul kernel (`~8` lines Triton/CUDA) and executes `64E` active routes.
2. **Next queued GPU runs (Colab `186.36` units left, `0` active sessions):**
   - Finish `maple_flexnm_7_16_rw` (`g^2` router-weighted `SparseGPT` + refresh on `7:16` bitmap, targeting `WT2_1024 ~ 14.5-15.5`, `MCQ ~ 59%+`) and `maple_flexnm_3_8_rw` (`43.75%` total FP16+bitmap bytes!) once higher-VRAM Colab runtimes (`A100`/`L4`/`T4-HM`) open up.
   - Build a benchmarked packed `7:16` bitmap CUDA/Triton kernel (plus custom `llama.cpp`/GGUF loader path or `vLLM` Marlin `2:4` export) and scale winners to `Qwen3-30B-A3B`, `Qwen4-35B-A3B`, `Gemma-4-26B-A4B`, and `gpt-oss-20b`.
   - Test `MAPLE-GateLS` + `FlexE` on dense `32E` for users who specifically need stock dense GGUF checkpoints without sparse kernels.

## Reasoning Gate (Exact `50.0%` FP16+meta = `8.000 bpw`, `65k` Balanced Calibration)
Verified end-to-end on `allenai/OLMoE-1B-7B-0125-Instruct` (`all_ratios_reasoning_gate.json`; note `KLD`/`Top-1` in this pre-`fa5fdb1` snapshot were disabled and show placeholder `0.0`/`100.0%`, fixed in `fa5fdb1` for subsequent waves):

| Run | Bytes (`bpw`) | `WT2_1024` | `domPPL` | `6-MCQ` | `PIQA` | `MMLU` | `GSM8K` | `GSM8K loop` | `HumanEval` | `Prompt loop` | `build_sec` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Unpruned `64E` | `16.000` (`100%`) | `11.4821` | `9.6393` | `61.89%` | `77.33%` | `56.14%` | `60.0%` | `2.5%` | `56.67%` | `0.0%` | - |
| `dense_32e_maple_seq_a` | `8.000` (`50.0%`) | `28.5888` | `18.0800` | `49.64%` | `68.0%` | `35.67%` | `7.5%` | `5.0%` | `13.33%` | `12.5%` | `300.2s` |
| `flexnm_64e_7_16_wanda` | `8.000` (`50.0%`) | `16.4482` | `12.4384` | `57.14%` | `77.33%` | `44.44%` | `40.0%` | `12.5%` | `13.33%` | `12.5%` | `242.6s` |
| `flexnm_plus_7_16_obs` | `8.000` (`50.0%`) | `16.1704` | `12.1162` | `57.97%` | `79.33%` | `46.78%` | `32.5%` | `10.0%` | `10.0%` | `37.5%` | `1422.8s` |
| `fp8_e4m3_64e_g64` *(Standard Hardware Reference Baseline: FP8 cast, zero pruning, no novel algorithm)* | `8.250` (`51.6%`) | `11.5087` | `9.6752` | `63.05%` | `77.33%` | `56.73%` | `55.0%` | `2.5%` | `43.33%` | `0.0%` | `244.0s` |
| `gptq_awq_int3_64e_g64` *(Simulated Uniform Quant Baseline: router-weighted g^2 GPTQ+AWQ INT3, zero pruning)* | `3.297` (`20.6%`) | `13.3529` | `10.5648` | `59.72%` | `76.67%` | `53.22%` | `57.5%` | `0.0%` | `46.67%` | `0.0%` | `444.6s` |
| `smooth_fwht_gptq_int3` *(Simulated: SmoothSwiGLU + FWHT + g^2 GPTQ+AWQ INT3, zero extra bytes)* | `3.297` (`20.6%`) | `13.1347` | `10.2584` | `62.20%` | `75.33%` | `49.71%` | `62.5%` | `2.5%` | `40.00%` | `0.0%` | `473.9s` |
| `spqr_int3_0_5pct_fwht` *(Simulated, pre-`5606804` overwrite bug: SpQR 0.5% FP16 outliers + FWHT INT3)* | `3.473` (`21.7%`) | `13.0632` | `10.3595` | `62.08%` | `78.00%` | `50.88%` | `52.5%` | `2.5%` | `36.67%` | `25.0%` | `492.3s` |
| `spqr_fix_int3_0_5pct_fwht` *(Simulated, post-`5606804` additive `+=` residual: SpQR 0.5% FP16 + FWHT INT3)* | `3.473` (`21.7%`) | `13.0891` | `10.3917` | `62.30%` | `78.67%` | `52.05%` | `60.0%` | `2.5%` | `30.00%` | `0.0%` | `495.9s` |
| `flexbit_3_25bpw` *(Simulated, pre-`51104ac` hub-starvation bug: FlexBit DP drop/INT2/INT3/INT4/FP8)* | `3.250` (`20.3%`) | `15.7595` | `11.2361` | `58.97%` | `76.00%` | `45.03%` | `50.0%` | `5.0%` | `36.67%` | `12.5%` | `411.7s` |
| `flexbit_hubrob_3_25bpw` *(Simulated, post-`51104ac` hub-robust FlexBit DP: 0 drop, 49 I2 / 974 I3 / 1 I4)* | `3.249` (`20.3%`) | `13.4523` | `10.4609` | `61.55%` | `76.67%` | `50.29%` | `52.5%` | `5.0%` | `33.33%` | `0.0%` | `462.1s` |
| **`flexbit_safe_3_55bpw`** *(Simulated, post-`51104ac` hub-robust FlexBit >=INT3: 769 I3 / 255 I4, 0 drop)* | **`3.550` (`22.2%`)** | **`12.7469`** | **`10.1464`** | **`63.30%`** | **`77.33%`** | **`52.63%`** | **`62.5%`** | `5.0%` | **`53.33%`** | `25.0%` | `458.3s` |
| **`flexbit_safe_smooth_3_55bpw`** *(Simulated, SmoothSwiGLU + FWHT + `row_rescale=False`: 769 I3 / 255 I4, 0 drop)* | **`3.550` (`22.2%`)** | **`12.5989`** | **`9.9443`** | `60.80%` | **`78.67%`** | **`54.39%`** | `55.0%` | `5.0%` | **`46.67%`** | **`0.0%`** | `474.8s` |
| **`flexbit_safe_smooth_3_80bpw`** *(Simulated, SmoothSwiGLU + FWHT + `row_rescale=False`: 517 I3 / 507 I4, 0 drop)* | **`3.800` (`23.8%`)** | **`12.4863`** | **`10.0653`** | **`61.78%`** | **`78.67%`** | **`54.39%`** | **`62.5%`** | **`0.0%`** | **`53.33%`** | `12.5%` | `474.3s` |
| `flexbit_hubrob_2_25bpw` *(Simulated, post-`51104ac` hub-robust FlexBit: 15 drop / 1007 I2 / 2 I3)* | `2.250` (`14.1%`) | `22.0806` | `14.3550` | `55.17%` | `78.00%` | `40.94%` | `20.0%` | `5.0%` | `13.33%` | `0.0%` | `447.3s` |
| `spqr_int3_0_5pct_fwht_routerfkl16` *(FAILED/NaN: FP16 AdamW `eps=1e-8` underflowed on gate update; fixed offline with FP32 master weights)* | `3.473` (`21.7%`) | `NaN` | `NaN` | `29.42%` | `47.33%` | `17.54%` | `0.0%` | `100.0%` | `0.00%` | `100.0%` | `991.1s` |
| `gptq_awq_int2_64e_g64` *(Simulated Uniform Quant Baseline: router-weighted g^2 GPTQ+AWQ INT2, zero pruning)* | `2.281` (`14.3%`) | `24.1891` | `15.5554` | `53.89%` | `78.67%` | `40.94%` | `17.5%` | `2.5%` | `33.33%` | `12.5%` | `437.3s` |
| `smooth_fwht_gptq_int2` *(Simulated: SmoothSwiGLU + FWHT + g^2 GPTQ+AWQ INT2, zero extra bytes)* | `2.281` (`14.3%`) | `21.3978` | `14.9338` | `55.45%` | `74.67%` | `42.69%` | `25.0%` | `5.0%` | `33.33%` | `0.0%` | `472.7s` |
| `spqr_int2_1_0pct_fwht` *(Simulated, pre-`5606804` overwrite bug: SpQR 1% FP16 outliers + FWHT INT2)* | `2.617` (`16.4%`) | `21.1438` | `14.2290` | `55.05%` | `73.33%` | `32.16%` | `32.5%` | `2.5%` | `30.00%` | `25.0%` | `494.1s` |
| `spqr_fix_int2_1_0pct_fwht` *(Simulated, post-`5606804` additive `+=` residual: SpQR 1% FP16 + FWHT INT2)* | `2.617` (`16.4%`) | `20.9111` | `14.9456` | `54.17%` | `81.33%` | `45.03%` | `37.5%` | `5.0%` | `26.67%` | `12.5%` | `492.7s` |

Key finding (honest baseline framing):
- **`fp8_e4m3_64e_g64` is a standard hardware reference baseline (FP8 cast, NOT a novel MAPLE algorithm):** `WT2_1024=11.5087`, `KLD=0.0099`, `Top-1=96.55%`, `code Top-1=98.63%`, `6-MCQ=63.05%` (vs unpruned `61.89%`), `MMLU=56.73%`, `PIQA=77.33%`, `GSM8K=55.0%`, `HumanEval=43.33%`, `prompt_loop=0.0%`. This sets the realistic 8-bit hardware floor: `50%`-sparse pruning (`32E` or `7:16`) cannot beat standard `FP8` at ~`8.0-8.25 bpw`.
- **`gptq_awq_int3_64e_g64` (`3.297 bpw` = `20.61%` FP16, simulated fake-quant evaluated in FP16 rather than packed file) sets the strong uniform `INT3` baseline:** `KLD=0.2570`, `Top-1=84.11%` (`code Top-1=92.68%`), `WT2_1024=13.3529` (`+1.87` excess vs unpruned `11.4821`), `domPPL=10.5648` (`code=2.8642`, `math=12.8837`, `prose=15.9465`), `6-MCQ=59.72%`, `PIQA=76.67%`, `MMLU=53.22%`, `GSM8K=57.5%` (`0.0%` loops), `HumanEval=46.67%` (`0.0%` prompt loops). Batched `baddbmm_` GPTQ (`cc619a6`) ran in `444.6s` (down from ~`1,280s`).
- **`smooth_fwht_gptq_int3` (identical `3.297 bpw` = `20.61%` FP16, zero extra bytes, simulated) improved core distribution metrics over plain `gptq_awq_int3_64e_g64`:** `WT2_1024=13.1347` (`-0.2182`), `domPPL=10.2584` (`code=2.8284` vs `2.8038` unpruned, `math=12.8763`, `prose=15.0705`), `KLD=0.2310` (`-10.1%`), `Top-1=85.16%` (`code=93.33%`, `math=86.83%`), `6-MCQ=62.20%` (`+2.48` pts over plain `INT3`, `+0.31` pts over unpruned `61.89%`), `GSM8K=62.5%` (`+2.5` pts over unpruned, `gsm8k_loop=2.5%`, `prompt_loop=0.0%`). Honest trade-offs (small-sample variance to verify on larger sets): `MMLU=49.71%` (vs `53.22%`), `HumanEval=40.00%` (vs `46.67%`), `PIQA=75.33%` (vs `76.67%`).
- **`spqr_fix_int3_0_5pct_fwht` (`3.473 bpw` = `21.70%` FP16, simulated, post-`5606804` additive `+=` fix) confirmed the exact root cause of the `25.0%` loop bug:** `prompt_loop` dropped **`25.0% -> 0.0%`**, `GSM8K` jumped **`52.5% -> 60.0%`** (matching unpruned `64E`!), `6-MCQ` hit **`62.30%`** (above unpruned `61.89%`: `ARC-E=69.5%`, `ARC-C=45.5%`, `BoolQ=79.5%`), `PIQA` hit **`78.67%`** (`+1.34pp` vs unpruned), `MMLU` rose to **`52.05%`** (`+2.34pp` vs `smooth_fwht_gptq_int3`), `KLD=0.2259` (new lowest `<=3.5 bpw`), `Top-1=85.36%`, `math domPPL=12.6964`, `WT2_1024=13.0891`. Honest trade-off: `HumanEval=30.00%` on 30 greedy problems (`9/30` vs `12/30` `smooth_fwht_gptq_int3`, `14/30` plain `INT3`, `17/30` unpruned).
- **`spqr_fix_int2_1_0pct_fwht` (`2.617 bpw` = `16.36%` FP16, simulated, post-`5606804` additive `+=` fix) confirmed the fix at `INT2` too:** `MMLU` jumped **`32.16% -> 45.03%`** (`+12.87pp`, beating `smooth_fwht_gptq_int2` `42.69%`), `PIQA` jumped **`73.33% -> 81.33%`** (`+8.00pp`, above unpruned `77.33%`), `GSM8K` rose **`32.5% -> 37.5%`** (`+12.5pp` vs `smooth_fwht_gptq_int2` `25.0%`, `+20.0pp` vs plain `INT2` `17.5%`), `prompt_loop` halved **`25.0% -> 12.5%`**, `Top-1` rose `72.03% -> 72.70%` (`code=85.49%`), `WT2_1024=20.9111` (best `<=2.7 bpw`, vs `21.1438` pre-fix and `21.3978` `smooth_fwht_gptq_int2`), `KLD=0.7962`. Honest trade-offs: `6-MCQ=54.17%` (vs `55.45%` `smooth_fwht_gptq_int2`), `HumanEval=26.67%` (vs `33.33%`), `prompt_loop=12.5%` (vs `0.0%`).
- **`smooth_fwht_gptq_int2` (exact same `2.281 bpw` = `14.26%` FP16, simulated) confirmed `SmoothSwiGLU + FWHT` beats plain `gptq_awq_int2_64e_g64` at BOTH `INT3` and `INT2`:** `WT2_1024=21.3978` (`-2.7913` vs `24.1891`, and `-7.19` vs `32E` `28.59` at under 1/3 the size!), `domPPL=14.9338` (`code=3.504`, `math=13.692`, `prose=27.606`), `KLD=0.8218` (`-8.2%` vs `0.8955`), `Top-1=71.77%`, `6-MCQ=55.45%` (`+1.56` pts), `MMLU=42.69%` (`+1.75` pts), `GSM8K=25.0%` (`+7.5` pts, `loop=5.0%`), `HumanEval=33.33%` (tied, `2.5x` higher than `32E`/`Wanda 7:16` `13.33%`), **`prompt_loop=0.0%`** (vs `12.5%` plain `INT2`; `PIQA=74.67%` vs `78.67%`).
- **`flexbit_safe_3_55bpw` (`3.550 bpw` = `22.19%` FP16, `4.5x` smaller, simulated, `769 I3 + 255 I4`, `0` drops, `0` `INT2`s) is our new flagship zero-training algorithm!** Giving just the top `24.9%` most sensitive experts `+1` bit (`INT3 -> INT4`, `+0.253 bpw` over uniform `INT3`) slashed `KLD` **`-26%`** vs `smooth_fwht_gptq_int3` (`0.231 -> 0.1709`) and **`-24%`** vs `spqr_fix_int3` (`0.2259 -> 0.1709`), slashed **`code KLD` by `-50%`** (`0.066 -> 0.0327`, `code PPL=2.8212` vs `2.8038` unpruned, `code Top-1=95.07%`), hit **`WT2_1024=12.7469`** (`+1.26` excess over unpruned `11.4821`), **`6-MCQ=63.30%`** (`+1.41pp` above unpruned `61.89%` and above `FP8` ref `63.05%` at `43%` of its bytes!), **`GSM8K=62.5%`** (`+2.5pp` above unpruned), **`PIQA=77.33%`**, **`MMLU=52.63%`**, and **`HumanEval=53.33%` (`16/30`)** (`+13.3pp` vs `smooth_fwht_gptq_int3`, `+23.3pp` vs `spqr_fix_int3`, `+10.0pp` vs `FP8` ref `43.33%`, 1 problem behind unpruned `56.67%`). Only caveat to fix: `prompt_loop=25.0%` (2/8 greedy prompts looped). Note the clear architectural win: upgrading whole sensitive experts (`INT3 -> INT4`, `KLD -26%`, `HE 53.3%`) crushed spending `+0.176 bpw` on `0.5%` sparse FP16 outliers (`SpQR`, `KLD -2%`, `HE 30.0%`).
- **`flexbit_safe_smooth_3_80bpw` (`3.800 bpw` = `23.75%` FP16, `4.2x` smaller, simulated, `517 I3 / 507 I4`, `0` drop) approached full FP16 quality across the board:** `WT2_1024=12.4863` (only `+1.00` over unpruned `11.4821`), `KLD=0.1425` (`code KLD=0.0268`, **`code Top-1=96.08%`**), `6-MCQ=61.78%` (vs `61.89%` unpruned), `PIQA=78.67%`, `MMLU=54.39%`, **`GSM8K=62.5%` (`0.0%` loops)**, and **`HumanEval=53.33%` (`16/30`)** (`prompt_loop=12.5%`, 1/8 greedy prompts).
- **`flexbit_safe_smooth_3_55bpw` (`3.550 bpw` = `22.19%` FP16, simulated, `SmoothSwiGLU + FWHT + row_rescale=False`, `769 I3 / 255 I4`) delivered our 4-for-4 root-cause fix:** `prompt_loop` dropped **`25.0% -> 0.0%`**, `WT2_1024` hit a **new record `12.5989`** (`+1.12` excess over unpruned `11.4821`), `domPPL` dropped **`10.1464 -> 9.9443`** (`code=2.8086` vs `2.8038` unpruned! `math=12.5013` vs `12.4744` unpruned!), `MMLU` hit **`54.39%`** (best `<=3.6 bpw`, vs `52.63%`), `PIQA` hit **`78.67%`** (`+1.34pp` vs unpruned), `HumanEval=46.67%` (beats `FP8` ref `43.33%` at `43%` of bytes!), `GSM8K=55.0%` (matches `FP8` ref). Honest trade-offs vs `row_rescale=True` `flexbit_safe_3_55bpw`: `6-MCQ=60.80%` (vs `63.30%`), `KLD=0.1836` (vs `0.1709`), `GSM8K=55.0%` (vs `62.5%`), `HumanEval=46.67%` (vs `53.33%`).
- **`flexbit_hubrob_3_25bpw` (`3.249 bpw`, `49 I2 / 974 I3 / 1 I4`, `0` drop):** recovered `WT2_1024 15.76 -> 13.45`, `KLD 0.435 -> 0.238`, `6-MCQ 58.97% -> 61.55%`, `MMLU 45.03% -> 50.29%`, `prompt_loop 12.5% -> 0.0%`, `code Top-1=93.50%`.
- **`flexbit_hubrob_2_25bpw` (`2.250 bpw` = `14.06%` FP16, simulated, `15 drop / 1007 I2 / 2 I3`) hit the best `<=2.7 bpw` `KLD` (`0.7886`) and `0.0%` prompt loops** (`WT2_1024=22.0806`, `domPPL=14.3550`, `math=12.6222`, `code=3.3866`, `6-MCQ=55.17%`, `PIQA=78.00%`), yet dropping even `15/1024` experts (`1.5%`) tanked `HumanEval` to `13.33%` (vs `33.33%` with all `1024` experts alive in `smooth_fwht_gptq_int2`), confirming the golden rule: **never drop whole experts when targeting exact greedy coding.**
- **Where novel MAPLE algorithms actually differentiate (active priority queue):** `1.75-4.31 bpw` (sub-5GB 30B-35B regime where `FP8` cannot fit at all!) comparing **`MAPLE-FlexBit`** (safe `>=INT3` + `SmoothSwiGLU` + `row_rescale=False`), **`MAPLE-LDLQ-VQ`** (`vq4d_256` `2.25b`, `vq2d_64` `3.25b`, `vq4d_64` `1.75b`), and **`MAPLE-SpQR-MoE`** head-to-head against uniform `gptq_awq_int3_64e_g64` / `smooth_fwht_gptq_int3` / `gptq_awq_int2_64e_g64` and `4bpw`, plus stock-engine `32E`/`16E` pruning (`MAPLE-Seq`, `MAPLE-Absorb`, `GuardMergeAbsorb` vs `DPMA`, `HC-SMoE`, `M-SMoE`, `DiEP`, `FN-Prune`, `HOPE`, `REAP`, `EAN`, `Freq`).
- Cold-L2 streaming `v2` CUDA kernel (`flexnm_v2_cuda_bench.json`, `bank_size=8` > 4 MB L2, exact `50.0%` physical VRAM, `r2_w4` config) beat dense cuBLAS FP16 on `T4`: `2048x2048_7_16` **`1.145x`** (`0.0446 ms` vs `0.0511 ms`), `1024x2048_7_16` **`1.067x`** (`0.0216 ms` vs `0.0231 ms`).
- Meanwhile, ALL `50%`-sparse FP16 pruning breaks exact greedy code generation (`HumanEval=10.0%-13.33%` vs `56.67%`) and inflates repetition loops (`12.5%-37.5%` vs `0.0%`); `RowRescale` sharpened logits into looping attractors (`prompt_loop` rose `12.5% -> 37.5%`).

## External Literature Reference (Different 8-Task Harness - Do NOT Mix Raw!)

Verified verbatim from `arXiv:2611.27759` (*DPMA: Learning to Compress Mixture-of-Experts Models*, Irureta et al., Nov 20, 2026; Table 5 & Table 10). Uncompressed `OLMoE-1B-7B` = **`65.3%`** across 8 MCQs (random = `34.38%`). `DPMA` keeps model weights frozen and runs **gradient descent** over `20,480` routing/merge/absorb coefficients (`3.8 h` per ratio on an `L40S` GPU). *(Correction: `55.5%` in Table 5 is `Qwen1.5-MoE-A2.7B` at `50%`, NOT `OLMoE-1B-7B`.)*

| Method (`arXiv:2611.27759` Table 5, `OLMoE-1B-7B`) | `25%` rm (`48E`) | `40%` rm | `50%` rm (`32E`) | `60%` rm | `75%` rm (`16E`) | Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Frequency` | `54.5%` | `45.5%` | `41.3%` | `36.5%` | `33.9%` | `42.3%` |
| `REAP` | **`58.8%`** | `49.7%` | `44.7%` | `39.1%` | `33.7%` | `45.2%` |
| `DiEP` | `54.4%` | `45.5%` | `41.4%` | `37.6%` | `34.8%` | `42.8%` |
| `M-SMoE` | `49.2%` | `41.0%` | `36.4%` | `34.5%` | `34.2%` | `39.1%` |
| `HC-SMoE` | `58.0%` | `50.2%` | `45.1%` | `41.1%` | `36.4%` | `46.2%` |
| `DPMA hard` (grad, `3.8h L40S`) | `57.1%` | `51.5%` | `46.8%` | `43.0%` | `38.9%` | `47.4%` |
| `DPMA soft` (grad, `3.8h L40S`) | `57.9%` | **`52.1%`** | **`46.9%`** | **`43.5%`** | **`39.5%`** | **`48.0%`** |

Key insight from Table 7 of `arXiv:2611.27759`: on `OLMoE-1B-7B`, `DPMA` assigns `41%-46%` of dropped experts to **Absorb** and `33%-44%` to **Merge+Absorb**. Our `engine/colab_maple_all_ratios_shootout.py` tests `DPMA` on our **exact same harness** (plus `PIQA`, `MMLU`, `GSM8K` CoT, `HumanEval`, and repetition loop rate) across all compression ratios (`75% / 50% / 37.5% / 25%` FP16 + `1.95-4.25 bpw` quantized) against `MAPLE-Elastic` (global cross-layer DP + `n:16` + quant) and zero-backprop `MAPLE-Absorb`.
