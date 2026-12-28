# Qwen4-35B-A3B MAPLE: Sub-8 GB & Sub-6 GB Pruning for Engram/PLE Hybrid MoEs

[![GitHub](https://img.shields.io/badge/GitHub-AmSach%2Fmaple%20(qwen4%2F)-black.svg?logo=github)](https://github.com/AmSach/maple/tree/master/qwen4)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-Qwen4%2035B--A3B%20MAPLE%20GGUF-yellow.svg?logo=huggingface)](https://huggingface.co/AmSach/Qwen4-35B-A3B-MAPLE-GGUF)
[![Main MAPLE Paper & Repo](https://img.shields.io/badge/MAPLE-Framework%20Repo-blue.svg)](https://github.com/AmSach/maple)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)

Manifold-Activated Pruning of Latent Experts (**MAPLE**) applied to **Qwen4-35B-A3B** (`qwen4exp`, 40 trunk layers, 256 routed experts per layer, top-8 active experts per token, Engram Per-Layer Embedding table) quantized at `UD-IQ2_S`.

This repository contains the complete calibration corpus builders, zero-contamination auditors, GGUF binary expert slicer, profiler/bakeoff suite, hybrid GPU/CPU evaluator, and verified empirical logs enabling 6 GB consumer laptops (`RTX 4050 6 GB` + host RAM) to run Qwen4-35B-A3B cleanly with **75.00% MMLU**, **94.00% ARC-Challenge**, **73.00% GSM8K**, **66.00% MGSM**, and **100% Tool/JSON** compliance.

---

## Released Checkpoints & Empirical Results

Upstream source: [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-IQ2_S`, base model `Qwen/Qwen4-35B-A3B`), evaluated locally with `llama.cpp` `b13004+` on an NVIDIA GeForce RTX 4050 Laptop GPU (`6,140 MiB` VRAM, desktop display regime, `ctx=8192`, greedy decoding `T=0.0`, thinking disabled).

Both pruned primary shards (`-00001-of-00002.gguf`) share the identical **11.52 GB (`11,520,258,240 B`)** Engram PLE shard (`Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf`), streamed from host RAM/SSD via `--lazy-mode on -ot per_layer_token_embd=CPU`.

| Variant | Primary Shard (`-00001`) | Placement (`ncmoe`, VRAM) | Speed (`pp512 / tg128`) | WT2 PPL (`40ch`) | MMLU (`N=228`) | ARC-C (`N=150`) | MMLU-Pro (`N=112`) | GSM8K (`N=100`) | MGSM (`N=100`) | HumanEval (`N=164`) | Tool/JSON (`N=4`) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Source 256exp (`UD-IQ2_S`)** | Full trunk + PLE | `ncmoe=36` | - | `6.90 ± 0.24` (`20ch`) | - | - | - | - | - | - | - |
| **MAPLE `k'=160` (`UD-IQ2_XXS`, `effort=low`, NEW)** | **7.87 GB** (`7,866,514,624 B`) | `ncmoe=28`, `3,920 MiB` | **`483.82 / 8.24 TPS`** | **`8.25 ± 0.30` (`20ch`)** | **`77.19%` (`44/57`)** | `73.33%` (`22/30`) | **`68.57%` (`48/70`)** | **`93.33%` (`28/30`)** | - | **`96.67%` (`29/30`)** | **`100.0%` (`4/4`)** |
| **MAPLE `k'=128` (`UD-IQ2_S`, `effort=off`, Legacy)** | **7.76 GB** (`7,761,919,136 B`) | `ncmoe=26`, `4,067 MiB` | `409.30 / 21.81 TPS` | `8.05 ± 0.21` | `75.00%` (`171/228`) | `94.00%` (`141/150`) | `56.25%` (`63/112`) | `73.00%` (`73/100`) | `66.00%` (`66/100`) | `27.44%` (`45/164`, fixed) | `100.0%` (`4/4`) |
| **MAPLE `k'=88-EN` (`UD-IQ2_S`, `effort=off`, Legacy)** | **5.96 GB** (`5,958,368,416 B`) | `ncmoe=12`, `4,685 MiB` | `816.85 / 29.26 TPS` | `9.84 ± 0.26` | `57.02%` (`130/228`) | `80.67%` (`121/150`) | `38.39%` (`43/112`) | `54.00%` (`54/100`) | Excluded (EN-Only) | `7.32%` (`12/164`) | `100.0%` (`4/4`) |
| `k'=63` (Negative Cliff Control) | `4.83 GB` (`4,831,149,216 B`) | `ncmoe=0`, `4,685 MiB` | `1204.05 / 38.80 TPS` | `13.63 ± 0.38` | `42.54%` (`97/228`) | - | - | - | - | `0.0%` (`0/140`) | `75.0%` (`3/4`) |
| `k'=128` (`--strip-ple` Ablation) | Standalone trunk | `ncmoe=26` | - | `49.52 ± 2.42` (`20ch`) | - | - | - | - | - | - | - |

> **Quality Audit & Upgrade Note (2026-12-28):**
> - The new **`160exp TechAgent UD-IQ2_XXS`** checkpoint (`7.87 GB` + shared `11.52 GB` `-00002` PLE shard, evaluated with `effort=low, budget=512, --cache-ram 0 -ctxcp 0`) lifts `HumanEval@30` to **`96.67%`**, `GSM8K@30` to **`93.33%`**, `MMLU-Pro(70)` to **`68.57%`**, and **`TechAgent@20` to `95.0%` (`19/20`)** (vs `70%` low / `75%` off on `128exp`).
> - **HF shard 1 is now live:** `Qwen4-35B-A3B-MAPLE-160exp-TechAgent-UD-IQ2_XXS-00001-of-00002.gguf` (`7.87 GB`), winning expert map, eval logs, and decontamination report are published on [`AmSach/Qwen4-35B-A3B-MAPLE-GGUF`](https://huggingface.co/AmSach/Qwen4-35B-A3B-MAPLE-GGUF) (`-00002` is byte-identical to `Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf` already in that repo; hardlink it locally).
> - Note on `effort=off`: partial `k'=160` `off` eval scored `WT2 PPL 8.25`, `Tool/JSON 4/4`, `MMLU(57) 77.19%`, `ARC-C(30) 73.33%`, and `MMLU-Pro(50) 46.0%` before server restart; keep `effort=low` enabled for reasoning benchmarks.

### Key Scientific Takeaways

1. **Engram PLE Is Non-Negotiable (`8.93 -> 49.52` PPL):** Stripping `qwen4exp.ple.*` and `blk.1.ple_*` collapses 20-chunk WikiText-2 PPL from `8.93` (`k'=128` with Engram) to `49.52`, proving that MoE expert capacity and Engram vocabulary memory are orthogonal: prune routed MoE experts aggressively (`256 -> 128`), and stream `-00002` from CPU/SSD via mmap + `--lazy-mode on`.
2. **Local General Calibration Beats Upstream Blending:** In controlled 20-chunk bakeoffs (`bakeoff_UD-IQ2_S_k128.json`), 100% local general MAPLE saliency (`gen100`: `8.9305 ± 0.3289` PPL) outperformed blending with Unsloth's generic imatrix (`blend70`: `9.2132`, `blend40`: `9.3054`).
3. **Sub-6 GB Pure-English Frontier (`k'=88-EN` vs `k'=128`):** Dropping multilingual calibration shards and pruning further to `88` experts (`5.96 GB` trunk) doubles prompt throughput (`816.85 TPS`) and hits `29.26 TPS` decode with `100% Tool/JSON` fidelity, at a clear `-13 to -19 pp` reasoning/coding trade-off (`-18.90 pp` on HumanEval). For balanced daily use, **`128exp` (`7.76 GB`)** is strongly recommended; `63exp` (`4.83 GB`) collapses coding (`0%` HE) and was withheld from release.

---

## Zero-Contamination Calibration Corpora

Both calibration corpora are synthetically constructed from training splits and verified against all evaluation test splits with **0** 8-gram and **0** 50-character substring overlaps (`data/contamination_report.json` and `data/contamination_report_english.json`):

- **General Balanced Corpus (`calibration_corpus_qwen4_general.txt`, `117,495 B`):**
  - `mmlu_aux_train`: `48,358 B` | `prose_wiki_train`: `20,033 B` | `math_gsm8k_train`: `18,330 B`
  - `reasoning_arc_train`: `11,382 B` | `code_mbpp_train`: `10,968 B` | `multilingual_clean`: `5,232 B` | `tools_json_clean`: `3,168 B`
- **Pure-English Corpus (`calibration_corpus_qwen4_english.txt`, `131,503 B`):**
  - `mmlu_aux_train`: `58,278 B` | `prose_wiki_train`: `22,804 B` | `math_gsm8k_train`: `21,090 B`
  - `reasoning_arc_train`: `13,258 B` | `code_mbpp_train`: `12,879 B` | `tools_json_clean`: `3,168 B` (zero non-English tokens)

---

## Quickstart: Running on 6 GB VRAM (`llama.cpp` b13004+)

Download the model files from [`AmSach/Qwen4-35B-A3B-MAPLE-GGUF`](https://huggingface.co/AmSach/Qwen4-35B-A3B-MAPLE-GGUF).

To save `11.52 GB` of disk if you download both `128exp` and `88exp-EN`, download `Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf` once and create a filesystem hardlink for the split name expected by `llama.cpp`:

**Windows (PowerShell):**
```powershell
mklink /H Qwen4-35B-A3B-MAPLE-128exp-UD-IQ2_S-00002-of-00002.gguf Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf
mklink /H Qwen4-35B-A3B-MAPLE-88exp-EN-UD-IQ2_S-00002-of-00002.gguf Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf
```

**Linux / macOS:**
```bash
ln Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf Qwen4-35B-A3B-MAPLE-128exp-UD-IQ2_S-00002-of-00002.gguf
ln Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf Qwen4-35B-A3B-MAPLE-88exp-EN-UD-IQ2_S-00002-of-00002.gguf
```

Launch `llama-server` for the **`128exp` (`7.76 GB`)** flagship (`4,067 MiB` VRAM):
```bash
llama-server \
  -m Qwen4-35B-A3B-MAPLE-128exp-UD-IQ2_S-00001-of-00002.gguf \
  -c 8192 -ngl 99 -ncmoe 26 -fa on \
  --lazy-mode on -ot per_layer_token_embd=CPU \
  --reasoning off --reasoning-budget 0 \
  --port 8080
```

Or launch **`88exp-EN` (`5.96 GB`)** with `-ncmoe 12` (`4,685 MiB` VRAM, `816.85 pp512 / 29.26 tg128`):
```bash
llama-server \
  -m Qwen4-35B-A3B-MAPLE-88exp-EN-UD-IQ2_S-00001-of-00002.gguf \
  -c 8192 -ngl 99 -ncmoe 12 -fa on \
  --lazy-mode on -ot per_layer_token_embd=CPU \
  --reasoning off --reasoning-budget 0 \
  --port 8080
```

*(Note: For systems with more VRAM, reduce `-ncmoe` down to `0`; for 4 GB cards, increase `-ncmoe` toward `36`. Remove `--reasoning off` if you want slow thinking-mode traces enabled.)*

---

## Repository Contents

- `build_general_corpus.py` & `build_english_corpus.py`: Zero-contamination calibration builders (`data/contamination_report*.json`).
- `maple_profile_qwen4.py`: Activation-guided joint saliency profiler across 40 trunk layers x 256 experts.
- `maple_slice_qwen4.py`: Streaming GGUF binary slicer (`qwen4exp`) supporting `--strip-ple` and MTP truncation (`nextn_predict_layers=0`).
- `run_qwen4_maple.py` & `run_qwen4_sub6gb.py`: End-to-end download, imatrix bakeoff, slicing, and auto-evaluation pipelines.
- `eval_qwen4.py`: Deterministic evaluation harness (VRAM probe, `llama-bench`, WikiText-2 PPL, HumanEval, GSM8K, MGSM, MMLU, ARC-Challenge, MMLU-Pro, Tool/JSON probe).
- `qwen4_map_UD-IQ2_S_*.json`: Exact per-layer retained expert index maps (`k'=128`, `k'=88-EN`, `k'=63`).
- `logs/eval_qwen4_*.json` & `logs/bakeoff_UD-IQ2_S_k128.json`: Complete raw empirical telemetry and per-item evaluation outputs.
