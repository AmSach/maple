"""Unit tests for MAPLE profiler calibration gates, blending, and score modes."""

import os
import sys
import numpy as np
import pytest

sys.path.insert(0, r"E:\maple\engine")
import maple_profile_inkling2 as ink_prof


def test_validate_imatrix_rejects_sparse_work_imatrix():
    sparse_layers = [np.array([1, 5, 12, 18] + [250] * 124, dtype=np.float64) for _ in range(24)]
    with pytest.raises(ValueError, match="calibration gate failed"):
        ink_prof.validate_imatrix_coverage(sparse_layers, "imatrix_work.gguf", allow_sparse=False)


def test_validate_imatrix_allows_dense_imatrix():
    dense_layers = [np.full(128, 5000.0, dtype=np.float64) for _ in range(24)]
    stats = ink_prof.validate_imatrix_coverage(dense_layers, "imatrix_unsloth.gguf_file")
    assert stats["global_min_calls"] == 5000
    assert stats["mean_sparse_experts"] == 0.0


def test_compute_layer_scores_modes_and_zero_mask():
    counts = np.array([0.0, 100.0, 10.0], dtype=np.float64)
    sigma_bar = np.array([50.0, 400.0, 1000.0], dtype=np.float64)
    factors = np.array([10.0, 1.0, 5.0], dtype=np.float64)

    freq = ink_prof.compute_layer_scores(counts, sigma_bar, score_mode="freq")
    assert freq[0] == 0.0 and freq[1] > freq[2]

    cum = ink_prof.compute_layer_scores(counts, sigma_bar, score_mode="cum_energy")
    assert cum[0] == 0.0 and cum[2] > cum[1]

    proxy = ink_prof.compute_layer_scores(
        counts, sigma_bar, score_mode="reap_scale_proxy", weight_proxy_factor=factors
    )
    assert proxy[0] == 0.0
    assert proxy[1] == pytest.approx(100.0 * np.sqrt(4.0 + 1e-12) * 1.0, rel=1e-6)
    assert proxy[2] == pytest.approx(10.0 * np.sqrt(100.0 + 1e-12) * 5.0, rel=1e-6)


@pytest.mark.skipif(
    not os.path.exists(r"D:\models\inkling2_source\imatrix_work.gguf"),
    reason="local imatrix_work.gguf not present",
)
def test_real_imatrix_work_is_rejected_and_unsloth_passes(tmp_path):
    with pytest.raises(ValueError, match="calibration gate failed"):
        ink_prof.profile_inkling2(
            r"D:\models\inkling2_source\imatrix_work.gguf",
            str(tmp_path / "bad_map.json"),
            target_k=64,
        )
    result = ink_prof.profile_inkling2(
        r"D:\models\inkling2_source\imatrix_unsloth.gguf_file",
        str(tmp_path / "good_map.json"),
        target_k=64,
    )
    assert len(result) == 24
    assert all(len(experts) == 64 for experts in result.values())
