"""
Shared Windows 11 + RTX 4050 + Ryzen 7 7445HS (Zen 4) runtime tuning helpers
for MAPLE inference and benchmark runners.

Enforces single-slot isolation (-np 1), 6 physical Zen 4 cores ([0, 2, 4, 6, 8, 10]),
priority elevation, low-latency busy-wait GPU sync (-bs --poll 50), and
--load-mode none (-lm none) + idle background working-set trimming on hybrid MoE runs.
"""

import ctypes
import subprocess
from typing import Any

import psutil

PHYSICAL_ZEN4_CORES: list[int] = [0, 2, 4, 6, 8, 10]
DEFAULT_THREADS: int = 6

PROTECTED_PROCESS_TOKENS: tuple[str, ...] = (
    "llama",
    "ollama",
    "python",
    "antigravity",
    "language_server",
    "dwm",
    "csrss",
    "smss",
    "obsidian",
    "explorer",
    "powershell",
    "cmd",
)


def trim_background_working_sets() -> int:
    """Safely trim working sets of non-critical processes before hybrid CPU+GPU MoE runs."""
    # Step 1: Open Win32 process handles with query + quota rights only and skip protected apps.
    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    access_mask = 0x0400 | 0x0100
    trimmed_count = 0

    for proc in psutil.process_iter(["pid", "name"]):
        try:
            pid = int(proc.info["pid"])
            proc_name = (proc.info["name"] or "").lower()
            if pid <= 4 or any(token in proc_name for token in PROTECTED_PROCESS_TOKENS):
                continue
            handle = kernel32.OpenProcess(access_mask, False, pid)
            if handle:
                if psapi.EmptyWorkingSet(handle):
                    trimmed_count += 1
                kernel32.CloseHandle(handle)
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            continue

    return trimmed_count


def apply_zen4_process_tuning(proc_or_pid: int | subprocess.Popen[Any], is_hybrid_ncmoe: bool = False) -> dict[str, Any]:
    """Pin an active inference subprocess to the 6 physical Zen 4 cores and raise priority."""
    pid = int(proc_or_pid.pid) if isinstance(proc_or_pid, subprocess.Popen) else int(proc_or_pid)
    info: dict[str, Any] = {"pid": pid, "cores": PHYSICAL_ZEN4_CORES, "trimmed_processes": 0}

    # Step 1: Trim idle standby RAM ahead of hybrid CUDA_Host allocation to prevent paging.
    if is_hybrid_ncmoe:
        info["trimmed_processes"] = trim_background_working_sets()

    # Step 2: Pin thread scheduling onto physical Zen 4 cores [0, 2, 4, 6, 8, 10] and boost priority.
    try:
        proc = psutil.Process(pid)
        if hasattr(psutil, "HIGH_PRIORITY_CLASS"):
            proc.nice(psutil.HIGH_PRIORITY_CLASS)
        proc.cpu_affinity(PHYSICAL_ZEN4_CORES)
        info["tuned"] = True
    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError) as exc:
        info["tuned"] = False
        info["error"] = str(exc)

    return info


def tuned_server_flags(
    ncmoe: int,
    ub: int = 256,
    kv_type: str | None = "q8_0",
    batch_size: int = 512,
    use_busy_sync: bool = True,
) -> list[str]:
    """Build hardware-tuned llama-server CLI flags for RTX 4050 (6 GB WDDM) + Zen 4."""
    # Step 1: Enforce single-slot isolation (-np 1), 6 physical threads, and zero RAM checkpoint bloat.
    flags: list[str] = [
        "-b", str(batch_size),
        "-ub", str(ub),
        "-np", "1",
        "-t", str(DEFAULT_THREADS),
        "--poll", "50",
        "--prio", "2",
        "--cache-ram", "0",
        "-ctxcp", "0",
    ]
    if use_busy_sync:
        flags.append("-bs")
    if kv_type:
        flags += ["-ctk", kv_type, "-ctv", kv_type]

    # Step 2: Disable mmap on hybrid CPU+GPU (-ncmoe > 0) so Windows avoids Commit Thrash.
    if ncmoe > 0:
        flags += ["-ncmoe", str(ncmoe), "--no-op-offload", "-lm", "none"]
    return flags


def force_ipv4_socket() -> None:
    """Prefer IPv4 sockets inside downloader subprocesses when broken IPv6 routes stall TLS."""
    import socket

    orig_getaddrinfo = socket.getaddrinfo

    def _ipv4_only_getaddrinfo(host: Any, port: Any, family: int = 0, type: int = 0, proto: int = 0, flags: int = 0):
        return orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)

    socket.getaddrinfo = _ipv4_only_getaddrinfo
