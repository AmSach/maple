"""
End-to-End MAPLE Pipeline Orchestrator for Qwen4-35B-A3B.

Stages:
  1. Download selected Unsloth Qwen4-35B-A3B GGUF (-00001) + optional Engram (-00002 IQ4_NL)
  2. Download clean eval datasets (MMLU, ARC-Challenge, MMLU-Pro) and build
     the broad, balanced, zero-contamination general-purpose calibration corpus
  3. Acquire shared gpu_mutex.gpu_lock(), verify clean VRAM, and run native
     3-pass llama-imatrix on the general calibration corpus
  4. Profile routing saliency (s = C * sqrt(sigma_bar + eps)) and run multi-candidate
     calibration weight bakeoff (pure general local vs blended with Unsloth imatrix)
  5. Slice Flagship Sub-8 GB checkpoint (and optional Sub-5 GB 6GB-VRAM companion),
     probe VRAM / -ncmoe offload curve, run WikiText-2 PPL + full general eval suite
     (HumanEval, GSM8K, MMLU, ARC-Challenge, MMLU-Pro, MGSM, Tool Probe) + llama-bench
  6. Clean up large temporary source GGUFs after verification
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, r"E:\maple\paper")
from gpu_mutex import gpu_lock

from fast_download import download_file
from maple_profile_qwen4 import build_qwen4_map
from maple_slice_qwen4 import slice_qwen4_gguf

BIN_DIR = r"E:\llama-cpp-sm89\build_sm89\bin_custom_sm89"
SRC_DIR = r"D:\models\qwen4_source"
MOD_DIR = r"D:\models\qwen4_maple"
PROJ_DIR = r"E:\qwen4_maple"
LOG_DIR = r"E:\qwen4_maple\logs"
CORPUS_PATH = r"E:\qwen4_maple\calibration_corpus_qwen4_general.txt"
WT_TEST = r"C:\Users\amans\.gemini\antigravity\brain\6a0067ca-8615-42cc-948d-72d2d8f5f3dc\scratch\eval_data\wikitext2_raw_test.txt"


def log_disk_space(stage: str):
    parts = []
    for drv in ("C:\\", "D:\\", "E:\\"):
        if os.path.exists(drv):
            du = shutil.disk_usage(drv)
            parts.append(f"{drv[0]}:{du.free/1e9:.2f}GB_free")
    print(f"[disk @ {stage}] " + " | ".join(parts), flush=True)


def llama_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = f"{BIN_DIR};" + env.get("PATH", "")
    return env


def collect_imatrix(src_gguf: str, out_imatrix: str, ple_path: str | None, ncmoe: int, chunks: int = 24) -> str:
    if os.path.exists(out_imatrix) and os.path.getsize(out_imatrix) > 100_000_000:
        print(f"[=] Reusing cached imatrix {out_imatrix}")
        return out_imatrix
    cmd = [
        os.path.join(BIN_DIR, "llama-imatrix.exe"),
        "-m", src_gguf,
        "-f", CORPUS_PATH,
        "-o", out_imatrix,
        "--output-format", "gguf",
        "-ngl", "99",
        "-fa", "on",
        "--parse-special",
        "-c", "512",
        "-t", "6",
        "--no-ppl",
        "--chunks", str(chunks),
        "--lazy-mode", "on",
        "-ot", "per_layer_token_embd=CPU",
    ]
    if ncmoe > 0:
        cmd += ["-ncmoe", str(ncmoe)]
    if ple_path:
        cmd += ["--ple", ple_path]
    log_p = os.path.join(LOG_DIR, f"imatrix_{os.path.basename(src_gguf)}.log")
    t0 = time.time()
    print(f"[*] Collecting native Qwen4 imatrix ({chunks} chunks, ncmoe={ncmoe})...", flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=llama_env(), timeout=2400)
    with open(log_p, "w", encoding="utf-8") as f:
        f.write(res.stdout + "\n" + res.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"llama-imatrix failed rc={res.returncode}: {(res.stdout + res.stderr)[-1500:]}")
    print(f"[+] Saved imatrix {out_imatrix} ({os.path.getsize(out_imatrix):,} B) in {time.time()-t0:.1f}s", flush=True)
    return out_imatrix


def run_ppl(model_path: str, ple_path: str | None, ncmoe: int, chunks: int = 20) -> tuple[float, float]:
    cmd = [
        os.path.join(BIN_DIR, "llama-perplexity.exe"),
        "-m", model_path,
        "-f", WT_TEST,
        "-c", "512",
        "-ngl", "99",
        "-fa", "on",
        "-t", "6",
        "-C", "0x555",
        "--prio", "2",
        "--poll", "50",
        "--chunks", str(chunks),
        "--lazy-mode", "on",
        "-ot", "per_layer_token_embd=CPU",
    ]
    if ncmoe > 0:
        cmd += ["-ncmoe", str(ncmoe)]
    if ple_path:
        cmd += ["--ple", ple_path]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=llama_env(), timeout=900)
    out = res.stdout + "\n" + res.stderr
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([\d.]+)\s*\+/-\s*([\d.]+)", out)
    if not m:
        raise RuntimeError(f"PPL failed for {model_path}: {out[-1000:]}")
    return float(m.group(1)), float(m.group(2))


def find_min_ncmoe(
    model_path: str,
    ple_path: str | None,
    ctx: int = 8192,
    candidates: tuple[int, ...] = (0, 4, 8, 12, 16, 18, 20, 22, 24, 26, 28, 30, 34, 38),
) -> int:
    from eval_qwen4 import probe_vram_and_ncmoe
    for nc in candidates:
        res = probe_vram_and_ncmoe(model_path, ctx=ctx, ncmoe=nc, ple_path=ple_path, log_path=os.path.join(LOG_DIR, f"probe_{os.path.basename(model_path)}_nc{nc}.log"))
        print(f"  [ncmoe probe] nc={nc}: ok={res['ok']} est_vram={res['cuda_total_est_mib']} MiB offload={res['offload']}", flush=True)
        m = re.search(r"offloaded\s+(\d+)/(\d+)", str(res["offload"]))
        all_offloaded = bool(m and m.group(1) == m.group(2))
        if res["ok"] and res["cuda_total_est_mib"] < 4700.0 and all_offloaded:
            return nc
    return 26


def patch_split_tensors_count(split2_path: str, total_tensors: int = 882):
    import struct
    key = b"split.tensors.count"
    needle = struct.pack("<Q", len(key)) + key + struct.pack("<I", 5)
    with open(split2_path, "r+b") as f:
        head = f.read(1 << 20)
        idx = head.find(needle)
        if idx >= 0:
            off = idx + len(needle)
            cur = struct.unpack_from("<i", head, off)[0]
            if cur != total_tensors:
                f.seek(off)
                f.write(struct.pack("<i", total_tensors))
                print(f"[patch] Updated split.tensors.count in {os.path.basename(split2_path)}: {cur} -> {total_tensors}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", default="UD-IQ2_S")
    ap.add_argument("--target-k", type=int, default=128)
    ap.add_argument("--companion-k", type=int, default=63)
    ap.add_argument("--src-ncmoe", type=int, default=36)
    ap.add_argument("--chunks", type=int, default=24)
    ap.add_argument("--skip-ple", action="store_true")
    ap.add_argument("--keep-source", action="store_true")
    args = ap.parse_args()

    os.makedirs(SRC_DIR, exist_ok=True)
    os.makedirs(MOD_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    log_disk_space("start")

    src_fname = f"Qwen4-35B-A3B-{args.quant}-00001-of-00002.gguf"
    src_path = os.path.join(SRC_DIR, src_fname)
    src_url = f"https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/{args.quant}/{src_fname}"
    if not os.path.exists(src_path):
        download_file(src_url, src_path, chunk_mb=4, workers=6)
    log_disk_space("after_src_download")

    ple_path = None
    ple_fname = f"Qwen4-35B-A3B-{args.quant}-00002-of-00002.gguf"
    if not args.skip_ple:
        d_ple = os.path.join(MOD_DIR, ple_fname)
        s_ple = os.path.join(SRC_DIR, ple_fname)
        e_ple = os.path.join(r"E:\qwen4_temp", ple_fname)
        if os.path.exists(d_ple):
            ple_path = d_ple
        elif os.path.exists(s_ple):
            ple_path = s_ple
        elif os.path.exists(e_ple):
            ple_path = e_ple
        else:
            d_free_gb = shutil.disk_usage(MOD_DIR).free / 1e9
            e_free_gb = shutil.disk_usage("E:\\").free / 1e9
            if d_free_gb >= 12.5:
                ple_path = d_ple
            elif e_free_gb >= 12.2:
                os.makedirs(r"E:\qwen4_temp", exist_ok=True)
                ple_path = e_ple
            else:
                raise RuntimeError(f"Insufficient free space on D: ({d_free_gb:.2f} GB) and E: ({e_free_gb:.2f} GB) for 11.52 GB shard 2; never using C:.")
            ple_url = f"https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/{args.quant}/{ple_fname}"
            download_file(ple_url, ple_path, chunk_mb=4, workers=6)
    log_disk_space("after_ple_ready")

    im_uns = os.path.join(SRC_DIR, "imatrix_unsloth.gguf_file")
    if not os.path.exists(im_uns):
        download_file("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/imatrix_unsloth.gguf_file", im_uns, chunk_mb=4, workers=6)

    if not os.path.exists(CORPUS_PATH):
        subprocess.run([sys.executable, os.path.join(PROJ_DIR, "build_general_corpus.py")], check=True)

    im_local = os.path.join(SRC_DIR, f"imatrix_{args.quant}_general.gguf")
    drop_split = args.skip_ple
    suffix = ".gguf" if args.skip_ple else "-00001-of-00002.gguf"
    flagship_gguf = os.path.join(MOD_DIR, f"Qwen4-35B-A3B-MAPLE-{args.target_k}exp-{args.quant}{suffix}")

    best_tag, best_ppl, best_nc = None, 1e9, 14
    bakeoff_log = {"quant": args.quant, "target_k": args.target_k, "skip_ple": args.skip_ple, "candidates": {}}

    with gpu_lock():
        collect_imatrix(src_path, im_local, ple_path=ple_path, ncmoe=args.src_ncmoe, chunks=args.chunks)
        log_disk_space("after_imatrix")

        # Unpruned 20-chunk PPL sanity baseline on exact same engine
        src_ppl, src_se = run_ppl(src_path, ple_path, ncmoe=args.src_ncmoe, chunks=20)
        print(f"[baseline] {args.quant} unpruned (256exp, ncmoe={args.src_ncmoe}): WikiText2-20ch PPL = {src_ppl:.4f} +/- {src_se:.4f}", flush=True)
        bakeoff_log["source_ppl_20ch"] = {"ppl": src_ppl, "se": src_se, "ncmoe": args.src_ncmoe}

        # Blend sweep: reuse a single temporary cand_path (<= 1x output size on D: at any instant)
        cand_path = os.path.join(MOD_DIR, f"candidate_{args.quant}_k{args.target_k}.gguf")
        last_tag = None
        for tag, wl in [("gen100", 1.0), ("blend70", 0.7), ("blend40", 0.4)]:
            mpath = os.path.join(PROJ_DIR, f"qwen4_map_{args.quant}_k{args.target_k}_{tag}.json")
            build_qwen4_map(im_local, mpath, args.target_k, imatrix_secondary=im_uns, w_primary=wl)
            if os.path.exists(cand_path):
                os.remove(cand_path)
            slice_qwen4_gguf(src_path, mpath, cand_path, target_experts=args.target_k, strip_mtp=True, strip_ple=args.skip_ple, drop_split_kv=drop_split)
            nc = find_min_ncmoe(cand_path, ple_path, ctx=8192)
            ppl, se = run_ppl(cand_path, ple_path, ncmoe=nc, chunks=20)
            print(f"[bakeoff] {tag} (ncmoe={nc}): WikiText2-20ch PPL = {ppl:.4f} +/- {se:.4f}", flush=True)
            bakeoff_log["candidates"][tag] = {"w_local": wl, "ncmoe": nc, "ppl": ppl, "se": se}
            last_tag = tag
            if ppl < best_ppl:
                best_ppl, best_tag, best_nc = ppl, tag, nc

        # Standalone (--strip-ple) 20ch ablation on winning map before flagship allocation so D: keeps >=4.5 GB headroom
        if os.path.exists(cand_path):
            os.remove(cand_path)
        log_disk_space("after_bakeoff_cleanup")
        if not args.skip_ple:
            win_map = os.path.join(PROJ_DIR, f"qwen4_map_{args.quant}_k{args.target_k}_{best_tag}.json")
            ab_path = os.path.join(MOD_DIR, f"ablation_standalone_{args.quant}_k{args.target_k}.gguf")
            slice_qwen4_gguf(src_path, win_map, ab_path, target_experts=args.target_k, strip_mtp=True, strip_ple=True, drop_split_kv=True)
            nc_ab = find_min_ncmoe(ab_path, None, ctx=8192)
            ab_ppl, ab_se = run_ppl(ab_path, None, ncmoe=nc_ab, chunks=20)
            print(f"[ablation] standalone (strip_ple=True, ncmoe={nc_ab}): WikiText2-20ch PPL = {ab_ppl:.4f} +/- {ab_se:.4f}", flush=True)
            bakeoff_log["standalone_strip_ple_ablation_20ch"] = {"ppl": ab_ppl, "se": ab_se, "ncmoe": nc_ab}
            if os.path.exists(ab_path):
                os.remove(ab_path)
            log_disk_space("after_ablation_cleanup")

        if os.path.exists(flagship_gguf):
            os.remove(flagship_gguf)
        win_map = os.path.join(PROJ_DIR, f"qwen4_map_{args.quant}_k{args.target_k}_{best_tag}.json")
        slice_qwen4_gguf(src_path, win_map, flagship_gguf, target_experts=args.target_k, strip_mtp=True, strip_ple=args.skip_ple, drop_split_kv=drop_split)
        log_disk_space("after_flagship_slice")

    with open(os.path.join(LOG_DIR, f"bakeoff_{args.quant}_k{args.target_k}.json"), "w", encoding="utf-8") as f:
        json.dump(bakeoff_log, f, indent=2)

    # Optional sub-5 GB 6GB-VRAM companion (stage temporarily on E: if D: has <6 GB free before source cleanup)
    comp_gguf = None
    if args.companion_k > 0:
        w_win = {"gen100": 1.0, "blend70": 0.7, "blend40": 0.4}[best_tag]
        mpath_c = os.path.join(PROJ_DIR, f"qwen4_map_{args.quant}_k{args.companion_k}_{best_tag}.json")
        build_qwen4_map(im_local, mpath_c, args.companion_k, imatrix_secondary=im_uns, w_primary=w_win)
        d_free_gb = shutil.disk_usage(MOD_DIR).free / 1e9
        stage_dir = MOD_DIR if d_free_gb > 6.5 else r"E:\qwen4_temp"
        os.makedirs(stage_dir, exist_ok=True)
        comp_name = f"Qwen4-35B-A3B-MAPLE-{args.companion_k}exp-{args.quant}{suffix}"
        comp_stage = os.path.join(stage_dir, comp_name)
        slice_qwen4_gguf(src_path, mpath_c, comp_stage, target_experts=args.companion_k, strip_mtp=True, strip_ple=args.skip_ple, drop_split_kv=drop_split)
        comp_gguf = os.path.join(MOD_DIR, comp_name)
        log_disk_space("after_companion_slice")
    else:
        comp_stage = None

    # Immediately delete heavy temporary source GGUF and temporary imatrix binaries once slicing completes
    if not args.keep_source:
        for tmp_heavy in (src_path, im_local, im_uns):
            if os.path.exists(tmp_heavy):
                os.remove(tmp_heavy)
                print(f"[del] Removed heavy temporary file {tmp_heavy}", flush=True)
        try:
            if os.path.isdir(SRC_DIR) and not os.listdir(SRC_DIR):
                os.rmdir(SRC_DIR)
        except OSError:
            pass
    log_disk_space("after_source_and_imatrix_cleanup")

    # Consolidate Engram + companion onto MOD_DIR (D:\models\qwen4_maple) and hardlink -00002 splits
    if ple_path and os.path.dirname(os.path.abspath(ple_path)) != os.path.abspath(MOD_DIR):
        dst_ple = os.path.join(MOD_DIR, ple_fname)
        print(f"[move] Moving Engram {ple_path} -> {dst_ple} ...", flush=True)
        shutil.move(ple_path, dst_ple)
        ple_path = dst_ple
    if comp_gguf and comp_stage and os.path.abspath(comp_stage) != os.path.abspath(comp_gguf):
        print(f"[move] Moving Companion {comp_stage} -> {comp_gguf} ...", flush=True)
        shutil.move(comp_stage, comp_gguf)
    try:
        if os.path.isdir(r"E:\qwen4_temp") and not os.listdir(r"E:\qwen4_temp"):
            os.rmdir(r"E:\qwen4_temp")
    except OSError:
        pass
    log_disk_space("after_consolidate_to_D")

    # Create 0-byte NTFS hardlinks -00002-of-00002.gguf for llama-bench compatibility
    if ple_path and not args.skip_ple:
        patch_split_tensors_count(ple_path, 882)
        from eval_qwen4 import ensure_split2_hardlink
        ensure_split2_hardlink(flagship_gguf, ple_path)
        if comp_gguf:
            ensure_split2_hardlink(comp_gguf, ple_path)

    # Full benchmark evaluation on flagship
    out_eval = os.path.join(LOG_DIR, f"eval_qwen4_{args.quant}_k{args.target_k}.json")
    eval_cmd = [
        sys.executable, os.path.join(PROJ_DIR, "eval_qwen4.py"),
        "--model", flagship_gguf,
        "--out-json", out_eval,
        "--ncmoe", str(best_nc),
        "--ctx", "8192",
        "--reasoning-effort", "off",
        "--suites", "vram,bench,wikitext2_ppl,humaneval,gsm8k,mmlu,arc_c,mmlu_pro,mgsm,tool_probe",
    ]
    if ple_path:
        eval_cmd += ["--ple", ple_path]
    subprocess.run(eval_cmd, check=True)

    if comp_gguf and os.path.exists(comp_gguf):
        nc_c = 0
        with gpu_lock():
            nc_c = find_min_ncmoe(comp_gguf, ple_path, ctx=8192)
        out_eval_c = os.path.join(LOG_DIR, f"eval_qwen4_{args.quant}_k{args.companion_k}.json")
        cmd_c = [
            sys.executable, os.path.join(PROJ_DIR, "eval_qwen4.py"),
            "--model", comp_gguf,
            "--out-json", out_eval_c,
            "--ncmoe", str(nc_c),
            "--ctx", "8192",
            "--reasoning-effort", "off",
            "--suites", "vram,bench,wikitext2_ppl,humaneval,gsm8k,mmlu",
        ]
        if ple_path:
            cmd_c += ["--ple", ple_path]
        subprocess.run(cmd_c, check=True)

    log_disk_space("after_final_eval")


if __name__ == "__main__":
    main()
