"""
Smooth 20ms binary byte tailer for E:\\maple\\logs\\live_eval_stream.log.
Renders token-by-token generation, prompts, and grading rankings in real time.
"""

import codecs
import os
import sys
import time

LOG = r"E:\maple\logs\live_eval_stream.log"

def main():
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        # Enable ANSI escape colors on Windows console
        h = k32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if k32.GetConsoleMode(h, ctypes.byref(mode)):
            k32.SetConsoleMode(h, mode.value | 0x0004)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    if not os.path.exists(LOG):
        with open(LOG, "w", encoding="utf-8") as fh:
            fh.write("[MAPLE LIVE STREAM] Waiting for next token...\n")

    sys.stdout.write("\x1b]0;MAPLE REALTIME TOKEN + RANKING STREAM\x07")
    print(f"\x1b[96m\x1b[1m[MAPLE LIVE WALLPAPER STREAM ACTIVE - tailing {LOG} @ 20ms]\x1b[0m\n", flush=True)
    # Show last 8KB initially, then stream byte-by-byte at 20ms
    sz = os.path.getsize(LOG)
    pos = max(0, sz - 8192)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    f = open(LOG, "rb")
    try:
        f.seek(pos)
        while True:
            cur_sz = os.path.getsize(LOG) if os.path.exists(LOG) else 0
            if cur_sz < pos:
                f.close()
                while not os.path.exists(LOG):
                    time.sleep(0.05)
                f = open(LOG, "rb")
                pos = 0
                decoder.reset()
            chunk = f.read(8192)
            if chunk:
                pos += len(chunk)
                text = decoder.decode(chunk, final=False)
                if text:
                    sys.stdout.write(text)
                    sys.stdout.flush()
            else:
                time.sleep(0.02)
    finally:
        f.close()

if __name__ == "__main__":
    main()
