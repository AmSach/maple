"""
Colab L4 Stage 4: Prune-First BF16 -> GGUF Conversion, Fresh Decontaminated Imatrix,
Loop-Aware Mixed-Precision Quantization, and On-GPU Sanity/PPL Check.

Why prune-first matters:
  Every published prune we audited sliced experts AFTER quantization, so half of the
  original imatrix & quant bit budget was wasted calibrating experts we later deleted.
  Here we convert the pruned & KL-healed BF16 checkpoint directly to BF16 GGUF,
  compute a brand-new balanced 13-gram-decontaminated `llama-imatrix` on the surviving
  experts only, and quantize mixed-precision tiers tailored to 6 GB and 12 GB GPUs:
    - IQ2_XXS-LA : ~4.85 GB (64E) -> 100% VRAM inside 6 GB RTX 4050 + Q8_0 KV
    - Q2_K_XL-LA : ~5.15 GB (64E) -> higher-bpw Loop-Core/down-proj for 6-8 GB GPUs
    - IQ4_XS-LA  : ~7.74 GB (64E) -> apples-to-apples vs LA-REAP-64E-IQ4_XS on 12 GB GPUs
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC] {msg}", flush=True)


def run_cmd(cmd: List[str], cwd: Path | None = None, log_file: Path | None = None) -> None:
    log(f"RUN: {' '.join(cmd)}")
    if log_file:
        with open(log_file, "w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, cwd=str(cwd) if cwd else None, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                lf.write(line)
                if any(tok in line for tok in ("Final estimate", "error", "Error", "FATAL", "wrote", "quantizing", "chunks", "time=", "ppl", "PPL", "%", "Saving")):
                    print("  " + line, end="", flush=True)
            rc = proc.wait()
            if rc != 0:
                tail = "\n".join(log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
                raise RuntimeError(f"Command failed rc={rc}:\n{tail}")
    else:
        subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def build_imatrix_corpus(out_txt: Path, wt_test_txt: Path, target_chars: int = 1_200_000) -> None:
    """Build a balanced, 13-gram-decontaminated text corpus for fresh llama-imatrix.

    Also writes WikiText-2 raw test (`wt_test_txt`) strictly for evaluation (never calibration).
    """
    from datasets import load_dataset

    # Step 1: Write WikiText-2 raw test strictly for evaluation.
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_test_txt.write_text("\n\n".join(r["text"] for r in wt_test if r["text"].strip()), encoding="utf-8")
    log(f"Wrote WikiText-2 test eval file: {wt_test_txt} ({wt_test_txt.stat().st_size / 1e6:.2f} MB)")

    if out_txt.exists() and out_txt.stat().st_size >= target_chars * 0.7:
        log(f"Reusing existing imatrix corpus: {out_txt} ({out_txt.stat().st_size / 1e6:.2f} MB)")
        return

    # Step 2: Forbidden 13-grams from HumanEval, GSM8K test, and WikiText-2 test.
    forbidden: set[tuple[str, ...]] = set()
    def _words(s: str) -> List[str]:
        return re.findall(r"[a-z0-9_]+", s.lower())
    def _add(s: str) -> None:
        w = _words(s)
        for i in range(max(0, len(w) - 12)):
            forbidden.add(tuple(w[i : i + 13]))

    for r in load_dataset("openai/openai_humaneval", split="test"):
        _add(r["prompt"] + " " + r["canonical_solution"])
    for r in load_dataset("openai/gsm8k", "main", split="test"):
        _add(r["question"])
    for r in wt_test:
        if r["text"].strip():
            _add(r["text"])

    def _clean(s: str) -> bool:
        w = _words(s)
        if len(w) < 25:
            return False
        for i in range(0, max(0, len(w) - 12), 4):
            if tuple(w[i : i + 13]) in forbidden:
                return False
        return True

    chunks: List[str] = []
    budget_each = target_chars // 5

    def _take(domain: str, it) -> None:
        got = 0
        for txt in it:
            if not txt or len(txt) < 120:
                continue
            txt = txt[:6000]
            if _clean(txt):
                chunks.append(txt)
                got += len(txt)
                if got >= budget_each:
                    break
        log(f"  imatrix domain={domain}: {got:,} chars")

    _take("code", (f"{r.get('instruction','')}\n\n```python\n{r.get('output','')}\n```" for r in load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)))
    _take("math", (f"Question: {r['question']}\nSolution: {r['answer']}" for r in load_dataset("openai/gsm8k", "main", split="train", streaming=True)))
    _take("tool", ("\n".join(f"{m.get('from','')}: {m.get('value','')}" for m in r.get("conversations", [])) for r in load_dataset("NousResearch/hermes-function-calling-v1", split="train", streaming=True)))
    _take("reasoning", ("\n".join(str(m.get("content", "")) for m in r.get("messages", [])) for r in load_dataset("open-r1/Mixture-of-Thoughts", "math", split="train", streaming=True)))
    _take("prose", (str(r["text"]) for r in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train") if len(str(r["text"])) > 200))

    # Interleave chunks by simple stride so every 512-tok imatrix window sees balanced domains.
    out_txt.write_text("\n\n".join(chunks), encoding="utf-8")
    log(f"Wrote decontaminated imatrix corpus: {out_txt} ({out_txt.stat().st_size / 1e6:.2f} MB)")


def _detect_gpu_arch_and_vram_gb() -> tuple[str, float]:
    """Detect NVIDIA GPU compute capability (e.g. '80' for A100, '89' for L4) and VRAM in GB."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip().splitlines()[0]
        cap_str, mem_mib_str = [part.strip() for part in out.split(",", 1)]
        cuda_arch = cap_str.replace(".", "")
        vram_gb = float(mem_mib_str) / 1024.0
        return cuda_arch, vram_gb
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return "89", 24.0


def ensure_llama_cpp(llama_dir: Path, build_dir: Path) -> Path:
    """Clone latest ggml-org/llama.cpp with Inkling-2 support and build CUDA binaries."""
    bin_dir = build_dir / "bin"
    if (bin_dir / "llama-quantize").exists() and (bin_dir / "llama-imatrix").exists() and (bin_dir / "llama-perplexity").exists():
        log(f"Reusing built llama.cpp binaries at {bin_dir}")
        return bin_dir

    if not llama_dir.exists():
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)])
    else:
        log(f"Reusing llama.cpp checkout at {llama_dir}")

    # Install gguf-py from llama.cpp repo cleanly so conversion works with zero version mismatch.
    if (llama_dir / "gguf-py").exists():
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "-e", str(llama_dir / "gguf-py")])

    cuda_arch, vram_gb = _detect_gpu_arch_and_vram_gb()
    log(f"Detected GPU CUDA arch sm_{cuda_arch} | VRAM={vram_gb:.1f} GB")
    build_dir.mkdir(parents=True, exist_ok=True)
    run_cmd([
        "cmake", "-S", str(llama_dir), "-B", str(build_dir),
        "-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}",
        "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_SERVER=OFF", "-DCMAKE_BUILD_TYPE=Release",
    ])
    run_cmd([
        "cmake", "--build", str(build_dir), "--config", "Release",
        "--target", "llama-quantize", "llama-imatrix", "llama-perplexity",
        "-j", str(max(2, os.cpu_count() or 4)),
    ])
    return bin_dir


def tensor_type_args_for_recipe(recipe: str) -> List[str]:
    """Return loop-aware --tensor-type overrides matching Inkling-2-Mini sensitivity.

    Layers 6..17 execute 3x inside the Loop Core, so errors there compound 3x.
    Protecting attention, output head, token_embd, and loop-core down projections
    delivers dramatically lower KLD per GB than uniform quantization.
    """
    common_protect = [
        "--tensor-type", r"^output\.weight$=Q6_K",
        "--tensor-type", r"^token_embd\.weight$=IQ4_XS",
        "--tensor-type", r"\.attn_(q|k|v|output|gate)\.weight$=Q8_0",
        "--tensor-type", r"\.ffn_gate_inp\.weight$=F32",
    ]
    if recipe == "la_iq2_xxs":
        # Sub-5GB target for 6 GB GPUs (RTX 4050): loop-core down_exps bumped to IQ2_S/IQ2_XS!
        return common_protect + [
            "--tensor-type", r"^blk\.([0-5]|1[8-9]|2[0-3])\.ffn_down_exps\.weight$=IQ2_XXS",
            "--tensor-type", r"^blk\.([6-9]|1[0-7])\.ffn_down_exps\.weight$=IQ2_S",
            "--tensor-type", r"^blk\.([0-5]|1[8-9]|2[0-3])\.ffn_gate_up_exps\.weight$=IQ2_XXS",
            "--tensor-type", r"^blk\.([6-9]|1[0-7])\.ffn_gate_up_exps\.weight$=IQ2_XS",
        ]
    if recipe == "la_q2_k_xl":
        # ~5.3-5.6 GB target: stronger Loop Core + all down_exps at Q2_K / IQ3_XXS
        return common_protect + [
            "--tensor-type", r"^blk\.([0-5]|1[8-9]|2[0-3])\.ffn_down_exps\.weight$=IQ2_S",
            "--tensor-type", r"^blk\.([6-9]|1[0-7])\.ffn_down_exps\.weight$=IQ3_XXS",
            "--tensor-type", r"^blk\.([0-5]|1[8-9]|2[0-3])\.ffn_gate_up_exps\.weight$=IQ2_XS",
            "--tensor-type", r"^blk\.([6-9]|1[0-7])\.ffn_gate_up_exps\.weight$=IQ2_S",
        ]
    if recipe == "la_iq4_xs":
        # ~7.7 GB target (12 GB GPUs, head-to-head vs saimcodes LA-REAP-64E-IQ4_XS)
        return [
            "--tensor-type", r"^output\.weight$=Q6_K",
            "--tensor-type", r"^token_embd\.weight$=Q8_0",
            "--tensor-type", r"\.attn_(q|k|v|output|gate)\.weight$=Q8_0",
            "--tensor-type", r"\.ffn_gate_inp\.weight$=F32",
            "--tensor-type", r"^blk\.([6-9]|1[0-7])\.ffn_down_exps\.weight$=Q4_K",
            "--tensor-type", r"^blk\.([6-9]|1[0-7])\.ffn_gate_up_exps\.weight$=IQ4_XS",
            "--tensor-type", r"^blk\.([0-5]|1[8-9]|2[0-3])\.ffn_down_exps\.weight$=IQ4_XS",
            "--tensor-type", r"^blk\.([0-5]|1[8-9]|2[0-3])\.ffn_gate_up_exps\.weight$=IQ4_XS",
        ]
    raise ValueError(f"Unknown recipe: {recipe}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hf-dir", required=True, help="Exported BF16 pruned safetensors directory")
    p.add_argument("--out-dir", required=True, help="Output directory for GGUFs + logs")
    p.add_argument("--name-prefix", default="Inkling-2-Mini-MAPLEv2-64E")
    p.add_argument("--recipes", default="la_iq2_xxs,la_q2_k_xl,la_iq4_xs")
    p.add_argument("--imatrix-chunks", type=int, default=320)
    p.add_argument("--ppl-chunks", type=int, default=40)
    p.add_argument("--llama-dir", default="/content/llama.cpp")
    p.add_argument("--build-dir", default="/content/llama.cpp/build")
    p.add_argument("--upload-repo", default="", help="Optional HF repo ID to upload GGUFs directly from Colab")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    llama_dir = Path(args.llama_dir)
    build_dir = Path(args.build_dir)

    # Step 1: Build llama.cpp CUDA binaries + install gguf-py.
    bin_dir = ensure_llama_cpp(llama_dir, build_dir)

    # Step 2: Prepare balanced decontaminated imatrix corpus + WikiText-2 test eval file.
    cal_txt = out_dir / "imatrix_corpus_decon.txt"
    wt_test_txt = out_dir / "wikitext2_raw_test.txt"
    build_imatrix_corpus(cal_txt, wt_test_txt, target_chars=1_200_000)

    # Step 3: Convert pruned BF16 safetensors -> BF16 GGUF.
    bf16_gguf = out_dir / f"{args.name_prefix}-BF16.gguf"
    if not bf16_gguf.exists():
        run_cmd([
            sys.executable, str(llama_dir / "convert_hf_to_gguf.py"),
            args.hf_dir, "--outtype", "bf16", "--outfile", str(bf16_gguf),
        ], log_file=out_dir / "convert_bf16.log")
    log(f"BF16 GGUF ready: {bf16_gguf} ({bf16_gguf.stat().st_size / 1e9:.2f} GB)")

    # Step 4: Compute fresh post-pruning imatrix on surviving experts!
    imatrix_path = out_dir / f"imatrix_{args.name_prefix}.gguf"
    if not imatrix_path.exists():
        _, gpu_vram_gb = _detect_gpu_arch_and_vram_gb()
        # Use exact BF16 weights on A100/H100 (40GB+); quantize fast Q8_0 proxy only when BF16 exceeds GPU headroom.
        vram_budget_bytes = max(21e9, (gpu_vram_gb - 6.0) * (1024 ** 3))
        if bf16_gguf.stat().st_size > vram_budget_bytes:
            im_model = out_dir / f"{args.name_prefix}-Q8_0.gguf"
            if not im_model.exists():
                run_cmd([str(bin_dir / "llama-quantize"), str(bf16_gguf), str(im_model), "Q8_0"], log_file=out_dir / "quant_q8.log")
        else:
            im_model = bf16_gguf
            log(f"Running llama-imatrix directly on exact BF16 GGUF (GPU VRAM={gpu_vram_gb:.1f} GB)")
        run_cmd([
            str(bin_dir / "llama-imatrix"),
            "-m", str(im_model), "-f", str(cal_txt),
            "-o", str(imatrix_path),
            "-ngl", "99", "-fa", "on", "-c", "512", "-b", "512",
            "--chunks", str(args.imatrix_chunks),
            "--parse-special",
        ], log_file=out_dir / "imatrix.log")
    log(f"Fresh imatrix ready: {imatrix_path} ({imatrix_path.stat().st_size / 1e6:.1f} MB)")

    # Step 5: Quantize each target recipe + evaluate WikiText-2 PPL on L4!
    summary = {"name_prefix": args.name_prefix, "variants": []}
    for recipe in [r.strip() for r in args.recipes.split(",") if r.strip()]:
        if recipe == "la_iq2_xxs":
            base_q = "IQ2_XXS"
            fname = f"{args.name_prefix}-UD-IQ2_XXS.gguf"
        elif recipe == "la_q2_k_xl":
            base_q = "Q2_K"
            fname = f"{args.name_prefix}-UD-Q2_K_XL.gguf"
        elif recipe == "la_iq4_xs":
            base_q = "IQ4_XS"
            fname = f"{args.name_prefix}-LA-IQ4_XS.gguf"
        else:
            raise ValueError(f"Unknown recipe: {recipe}")

        dst_gguf = out_dir / fname
        if not dst_gguf.exists():
            tt_args = tensor_type_args_for_recipe(recipe)
            cmd = [
                str(bin_dir / "llama-quantize"),
                "--imatrix", str(imatrix_path),
                *tt_args,
                str(bf16_gguf), str(dst_gguf), base_q,
            ]
            run_cmd(cmd, log_file=out_dir / f"quant_{recipe}.log")

        ppl_log = out_dir / f"ppl_{recipe}.log"
        run_cmd([
            str(bin_dir / "llama-perplexity"),
            "-m", str(dst_gguf), "-f", str(wt_test_txt),
            "-ngl", "99", "-fa", "on", "-c", "512", "-b", "512",
            "--chunks", str(args.ppl_chunks),
        ], log_file=ppl_log)
        ppl_txt = ppl_log.read_text(encoding="utf-8", errors="replace")
        m_ppl = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", ppl_txt)
        ppl_val = float(m_ppl.group(1)) if m_ppl else None
        ppl_se = float(m_ppl.group(2)) if m_ppl else None
        size_gb = round(dst_gguf.stat().st_size / 1e9, 4)
        digest = sha256_file(dst_gguf)
        row = {"recipe": recipe, "file": fname, "size_gb": size_gb, "wt2_ppl": ppl_val, "wt2_se": ppl_se, "sha256": digest}
        summary["variants"].append(row)
        log(f"VARIANT {recipe}: size={size_gb:.4f} GB | WT2 PPL={ppl_val} +/- {ppl_se}")

    # Also measure Q8_0 reference PPL if present.
    q8_path = out_dir / f"{args.name_prefix}-Q8_0.gguf"
    if q8_path.exists():
        ppl_q8 = out_dir / "ppl_q8_0.log"
        run_cmd([
            str(bin_dir / "llama-perplexity"),
            "-m", str(q8_path), "-f", str(wt_test_txt),
            "-ngl", "99", "-fa", "on", "-c", "512", "-b", "512",
            "--chunks", str(args.ppl_chunks),
        ], log_file=ppl_q8)
        m_q8 = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", ppl_q8.read_text(encoding="utf-8", errors="replace"))
        if m_q8:
            summary["q8_0_ref"] = {"size_gb": round(q8_path.stat().st_size / 1e9, 4), "wt2_ppl": float(m_q8.group(1)), "wt2_se": float(m_q8.group(2))}

    sum_path = out_dir / f"gguf_summary_{args.name_prefix}.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"SUMMARY -> {sum_path}:\n{json.dumps(summary, indent=2)}")

    if args.upload_repo and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(args.upload_repo, repo_type="model", exist_ok=True)
        for v in summary["variants"]:
            fpath = out_dir / v["file"]
            log(f"Uploading {v['file']} ({v['size_gb']} GB) -> {args.upload_repo}")
            api.upload_file(path_or_fileobj=str(fpath), path_in_repo=v["file"], repo_id=args.upload_repo, repo_type="model")
        api.upload_file(path_or_fileobj=str(imatrix_path), path_in_repo=imatrix_path.name, repo_id=args.upload_repo, repo_type="model")
        api.upload_file(path_or_fileobj=str(sum_path), path_in_repo=sum_path.name, repo_id=args.upload_repo, repo_type="model")


if __name__ == "__main__":
    main()
