"""
Non-intrusive background telemetry heartbeat for E:\\maple\\logs\\live_eval_stream.log.
Stays silent whenever token-by-token SSE streaming is active (mtime age < 29.0s).
Independently colorizes VRAM, RAM/disk, download %, and active server/imatrix phases.
"""

import glob
import os
import re
import shutil
import subprocess
import time

import psutil

LIVE_LOG = r"E:\maple\logs\live_eval_stream.log"

C_RESET = "\x1b[0m"
C_TS = "\x1b[38;5;242m"
C_VRAM = "\x1b[38;5;44m"
C_SYS = "\x1b[38;5;110m"
C_DL = "\x1b[38;5;39m"
C_SRV = "\x1b[38;5;214m"


def get_gpu() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=5, stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0]
        u, t, util = [x.strip() for x in out.split(",")]
        return f"{C_VRAM}VRAM {u}/{t} MiB ({util}% GPU){C_RESET}"
    except Exception:
        return f"{C_VRAM}VRAM n/a{C_RESET}"


def active_download_summary() -> str:
    targets = [
        ("Qwen4-UD-IQ2_XXS", r"D:\models\qwen4_source\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf", 11876524128),
        ("Inkling-UD-Q2_K_XL", r"D:\models\inkling2_source\Inkling-2-Mini-UD-Q2_K_XL.gguf", 9138716608),
        ("Qwen4-UD-IQ3_XXS", r"D:\models\qwen4_source\Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", 17214963808),
    ]
    parts = []
    for name, path, total in targets:
        st_path = path + ".part.state"
        if os.path.exists(st_path):
            try:
                with open(st_path, encoding="utf-8", errors="ignore") as f:
                    done_chunks = len({ln.strip() for ln in f if ln.strip()})
                cbytes = 8 * 1024 * 1024
                pct = min(100.0, done_chunks * cbytes / total * 100.0)
                parts.append(f"{C_DL}DL {name}: {pct:.1f}% ({done_chunks} chunks){C_RESET}")
            except Exception:
                pass
    return " | ".join(parts)


def active_server_or_imatrix() -> str:
    now = time.time()
    best_line = ""
    candidates = (
        glob.glob(r"E:\maple\logs\*.server.log")
        + glob.glob(r"E:\qwen4_maple\logs\*.server.log")
        + glob.glob(r"E:\maple\logs\*imatrix*.log")
        + glob.glob(r"E:\qwen4_maple\logs\*imatrix*.log")
    )
    recent = [(os.path.getmtime(p), p) for p in candidates if os.path.exists(p) and now - os.path.getmtime(p) < 25.0]
    if not recent:
        return ""
    recent.sort(reverse=True)
    _, newest = recent[0]
    try:
        with open(newest, "rb") as f:
            tail = f.read()[-4096:].decode("utf-8", errors="replace").splitlines()
        tag = os.path.basename(newest).replace(".json.server.log", "").replace(".server.log", "")
        for ln in reversed(tail):
            if "n_gen" in ln or "eval time" in ln or "prompt eval time" in ln or "chunk" in ln.lower() or "pass@" in ln:
                clean = re.sub(r"^\d+:\d+:\d+\.\d+\s*", "", ln).strip()
                best_line = f"{C_SRV}{tag}: {clean[:95]}{C_RESET}"
                break
    except Exception:
        pass
    return best_line


def main():
    if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS"):
        try:
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass
    os.makedirs(os.path.dirname(LIVE_LOG), exist_ok=True)
    while True:
        time.sleep(30)
        age = (time.time() - os.path.getmtime(LIVE_LOG)) if os.path.exists(LIVE_LOG) else 999.0
        if age < 29.0:
            continue
        gpu = get_gpu()
        vm = psutil.virtual_memory()
        d_free = shutil.disk_usage("D:\\").free / 1e9
        dl = active_download_summary()
        srv = active_server_or_imatrix()
        bits = [
            f"{C_TS}[{time.strftime('%H:%M:%S')}][PULSE]{C_RESET}",
            gpu,
            f"{C_SYS}RAM {vm.available/1e9:.2f}G free | D: {d_free:.2f}G free{C_RESET}",
        ]
        if dl:
            bits.append(dl)
        if srv:
            bits.append(srv)
        line = " | ".join(bits) + "\n"
        with open(LIVE_LOG, "a", encoding="utf-8", errors="replace") as f:
            f.write(line)
            f.flush()


if __name__ == "__main__":
    main()
