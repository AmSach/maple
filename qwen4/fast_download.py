"""
Fast multi-threaded HTTP Range downloader with resume and verification.
"""
import argparse
import os
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

_ORIG_GETADDRINFO = socket.getaddrinfo


def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    """Prefer IPv4 endpoints so broken IPv6 routes do not stall TLS handshakes."""
    return _ORIG_GETADDRINFO(host, port, socket.AF_INET, type, proto, flags)


socket.getaddrinfo = _ipv4_getaddrinfo


def download_file(url: str, output_path: str, chunk_mb: int = 4, workers: int = 6):
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    sess = requests.Session()
    sess.headers.update({"User-Agent": "Mozilla/5.0"})
    r = None
    for att in range(6):
        try:
            r = sess.head(url, allow_redirects=True, timeout=20)
            if r.status_code not in (200, 302):
                r = sess.get(url, stream=True, allow_redirects=True, timeout=20)
                r.close()
            break
        except Exception:
            if att == 5:
                raise
            time.sleep(2.0 * (att + 1))
    total_size = int(r.headers.get("content-length", 0))
    accept_ranges = r.headers.get("accept-ranges", "").lower()
    direct_url = r.url
    print(f"[dl] {os.path.basename(output_path)} | size={total_size:,} B ({total_size/1e9:.3f} GB) | ranges={accept_ranges}", flush=True)

    if total_size <= 0 or (accept_ranges != "bytes" and total_size < 16 * 1024 * 1024):
        tmp = output_path + ".part"
        t0 = time.time()
        with sess.get(direct_url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            got = 0
            with open(tmp, "wb") as f:
                for blk in resp.iter_content(chunk_size=1024 * 1024):
                    if blk:
                        f.write(blk)
                        got += len(blk)
        if os.path.exists(output_path):
            os.remove(output_path)
        os.rename(tmp, output_path)
        print(f"[+] Done single-stream: {got:,} B in {time.time()-t0:.1f}s", flush=True)
        return output_path

    chunk_size = chunk_mb * 1024 * 1024
    temp_path = output_path + ".part"
    state_file = temp_path + ".state"

    if not os.path.exists(temp_path) or os.path.getsize(temp_path) != total_size:
        if os.path.exists(state_file):
            os.remove(state_file)
        with open(temp_path, "wb") as f:
            f.seek(total_size - 1)
            f.write(b"\0")

    chunks = []
    for idx, start in enumerate(range(0, total_size, chunk_size)):
        end = min(start + chunk_size - 1, total_size - 1)
        chunks.append((idx, start, end))

    completed = set()
    if os.path.exists(state_file):
        with open(state_file, "r", encoding="utf-8") as f:
            completed = {int(ln.strip()) for ln in f if ln.strip()}

    rem = [c for c in chunks if c[0] not in completed]
    print(f"[dl] chunks={len(chunks)} ({len(completed)} cached, {len(rem)} remaining) workers={workers}", flush=True)
    if rem:
        file_lock = threading.Lock()
        state_lock = threading.Lock()
        url_lock = threading.Lock()
        url_box = [direct_url]
        done_bytes = sum(chunks[i][2] - chunks[i][1] + 1 for i in completed)
        t0 = time.time()
        last_t = [t0, done_bytes]

        adapter = requests.adapters.HTTPAdapter(pool_connections=workers + 4, pool_maxsize=workers + 4)
        dl_sess = requests.Session()
        dl_sess.mount("https://", adapter)
        dl_sess.mount("http://", adapter)

        def _refresh_url():
            with url_lock:
                try:
                    rr = sess.head(url, allow_redirects=True, timeout=20)
                    if rr.status_code not in (200, 302):
                        rr = sess.get(url, stream=True, allow_redirects=True, timeout=20)
                        rr.close()
                    url_box[0] = rr.url
                except Exception:
                    pass

        def _fetch(ci):
            idx, start, end = ci
            expected = end - start + 1
            buf = bytearray()
            for att in range(256):
                resp = None
                try:
                    cur_url = url_box[0]
                    req_start = start + len(buf)
                    if req_start > end:
                        break
                    t_last_byte = time.monotonic()
                    resp = requests.get(
                        cur_url,
                        headers={
                            "Range": f"bytes={req_start}-{end}",
                            "User-Agent": "Mozilla/5.0",
                            "Connection": "close",
                        },
                        timeout=(15, 35),
                        stream=True,
                    )
                    if resp.status_code in (401, 403):
                        _refresh_url()
                        raise RuntimeError(f"HTTP {resp.status_code} (refreshed CDN URL)")
                    if resp.status_code not in (200, 206):
                        raise RuntimeError(f"HTTP {resp.status_code}")
                    if resp.status_code == 200 and req_start != start:
                        buf.clear()
                    for piece in resp.iter_content(chunk_size=64 * 1024):
                        now_m = time.monotonic()
                        if piece:
                            buf.extend(piece)
                            t_last_byte = now_m
                        elif now_m - t_last_byte > 35.0:
                            raise TimeoutError(f"Chunk {idx} idle-stalled >35s")
                    if len(buf) >= expected:
                        break
                    raise RuntimeError(f"Partial chunk {len(buf)}/{expected} (resuming)")
                except Exception as e:
                    if att % 4 == 0:
                        print(f"  [retry chunk={idx} att={att} got={len(buf)}/{expected}] {type(e).__name__}: {str(e)[:80]}", flush=True)
                    if att == 255:
                        raise RuntimeError(f"Chunk {idx} failed after {len(buf)}/{expected} B: {e}") from e
                    if att % 2 == 1 or "401" in str(e) or "403" in str(e):
                        _refresh_url()
                    time.sleep(min(10.0, 1.0 * (att % 5 + 1)))
                finally:
                    if resp is not None:
                        try:
                            resp.close()
                        except Exception:
                            pass
            data = bytes(buf[:expected])
            if len(data) != expected:
                raise RuntimeError(f"Short chunk {len(data)} != {expected}")
            with file_lock:
                with open(temp_path, "r+b") as f:
                    f.seek(start)
                    f.write(data)
            with state_lock:
                with open(state_file, "a", encoding="utf-8") as f:
                    f.write(f"{idx}\n")
            return expected

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_fetch, c) for c in rem]
            for fut in as_completed(futs):
                done_bytes += fut.result()
                now = time.time()
                if now - last_t[0] >= 4.0 or done_bytes == total_size:
                    dt = max(now - last_t[0], 1e-6)
                    mbps = ((done_bytes - last_t[1]) / dt) / (1024 * 1024)
                    avg_mbps = ((done_bytes - sum(chunks[i][2] - chunks[i][1] + 1 for i in completed)) / max(now - t0, 1e-6)) / (1024 * 1024)
                    pct = done_bytes / total_size * 100.0
                    print(f"  {pct:5.1f}% | {done_bytes/1e9:.3f}/{total_size/1e9:.3f} GB | {mbps:5.2f} MB/s (avg {avg_mbps:5.2f} MB/s)", flush=True)
                    last_t[0] = now
                    last_t[1] = done_bytes

    if os.path.exists(output_path):
        os.remove(output_path)
    os.rename(temp_path, output_path)
    if os.path.exists(state_file):
        os.remove(state_file)
    print(f"[+] Saved {output_path} ({os.path.getsize(output_path):,} B)", flush=True)
    return output_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk-mb", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    download_file(args.url, args.out, args.chunk_mb, args.workers)
