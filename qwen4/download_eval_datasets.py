"""
Download clean evaluation & calibration datasets (strict train/test split separation)
using multi-threaded fast_download:
  - cais/mmlu: auxiliary_train (calibration), dev + test (MMLU eval)
  - allenai/ai2_arc (ARC-Challenge): train (calibration), test (ARC eval)
  - TIGER-Lab/MMLU-Pro: test (MMLU-Pro eval only)
"""
import os
from fast_download import download_file

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)

FILES = [
    ("mmlu_dev.parquet", "https://huggingface.co/api/datasets/cais/mmlu/parquet/all/dev/0.parquet"),
    ("mmlu_test.parquet", "https://huggingface.co/api/datasets/cais/mmlu/parquet/all/test/0.parquet"),
    ("arc_c_train.parquet", "https://huggingface.co/api/datasets/allenai/ai2_arc/parquet/ARC-Challenge/train/0.parquet"),
    ("arc_c_test.parquet", "https://huggingface.co/api/datasets/allenai/ai2_arc/parquet/ARC-Challenge/test/0.parquet"),
    ("mmlu_pro_test.parquet", "https://huggingface.co/api/datasets/TIGER-Lab/MMLU-Pro/parquet/default/test/0.parquet"),
    ("mmlu_aux_train.parquet", "https://huggingface.co/api/datasets/cais/mmlu/parquet/all/auxiliary_train/0.parquet"),
]

for fname, url in FILES:
    dst = os.path.join(DATA_DIR, fname)
    if os.path.exists(dst) and os.path.getsize(dst) > 1024:
        print(f"[=] Cached {fname} ({os.path.getsize(dst):,} B)")
        continue
    download_file(url, dst, chunk_mb=4, workers=6)
