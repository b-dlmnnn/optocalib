"""Correctness and latency tests for fused post-detect acceleration."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from optocalib import (
    benchmark_post_detect_uint8,
    calibrate_image,
    detect_homography,
    generate_calibration_card,
    numba_available,
    post_detect_linear,
    post_detect_uint8,
    warmup,
)
from optocalib.accelerate import HAS_NUMBA


@pytest.fixture
def card_and_H(tmp_path):
    path = str(tmp_path / "card.png")
    generate_calibration_card(path)
    img = cv2.imread(path)
    assert img is not None
    M, locked = detect_homography(img, 820, 360)
    assert locked is True
    assert M is not None
    return img, M


class TestPostDetectCorrectness:
    def test_numpy_fallback_runs(self, card_and_H):
        img, M = card_and_H
        out = post_detect_uint8(img, M, 820, 360, (35, 85, 95, 275), use_numba=False)
        assert out["backend"] == "numpy"
        assert out["image"].shape == (360, 820, 3)
        assert out["image"].dtype == np.uint8
        assert out["ref_before"].shape[0] == 275 - 85
        assert len(out["gains_bgr"]) == 3

    def test_numba_matches_numpy(self, card_and_H):
        if not HAS_NUMBA:
            pytest.skip("numba not installed")
        img, M = card_and_H
        warmup()
        a = post_detect_uint8(img, M, 820, 360, (35, 85, 95, 275), use_numba=True)
        b = post_detect_uint8(img, M, 820, 360, (35, 85, 95, 275), use_numba=False)
        assert a["backend"] == "numba"
        assert b["backend"] == "numpy"
        # Bilinear / rounding may differ slightly vs OpenCV; allow small tolerance
        assert np.mean(np.abs(a["image"].astype(np.int16) - b["image"].astype(np.int16))) < 2.0
        assert np.allclose(a["gains_bgr"], b["gains_bgr"], rtol=0.02, atol=0.02)

    def test_resize_path_without_homography(self):
        img = np.full((200, 400, 3), 180, dtype=np.uint8)
        out = post_detect_uint8(img, None, 820, 360, (35, 85, 95, 275), use_numba=False)
        assert out["image"].shape == (360, 820, 3)
        # Near-neutral gray → gains near 240/180
        assert np.allclose(out["gains_bgr"], np.full(3, 240.0 / 180.0), rtol=0.05)

    def test_linear_path_numpy(self):
        src = np.full((180, 410, 3), 0.4, dtype=np.float32)
        # Mild BGR tint
        src[..., 0] *= 1.2
        src[..., 2] *= 0.8
        M = np.eye(3, dtype=np.float64)
        # Identity maps src size ≠ out size — use None resize mapping instead
        out = post_detect_linear(src, None, 820, 360, (35, 85, 95, 275), target_linear=1.0, use_numba=False)
        assert out["backend"] == "numpy"
        assert out["image_linear"].dtype == np.float32
        assert float(out["image_linear"].max()) <= 1.0 + 1e-5
        # After WB, ref mean should be near target
        x1, y1, x2, y2 = 35, 85, 95, 275
        mean = out["image_linear"][y1:y2, x1:x2].mean(axis=(0, 1))
        assert np.allclose(mean, np.ones(3), atol=0.05)

    def test_linear_numba_matches_numpy(self):
        if not HAS_NUMBA:
            pytest.skip("numba not installed")
        src = np.full((360, 820, 3), 0.35, dtype=np.float32)
        src[..., 0] *= 1.15
        M = np.eye(3, dtype=np.float64)
        warmup()
        a = post_detect_linear(src, M, 820, 360, (35, 85, 95, 275), use_numba=True)
        b = post_detect_linear(src, M, 820, 360, (35, 85, 95, 275), use_numba=False)
        assert np.mean(np.abs(a["image_linear"] - b["image_linear"])) < 0.02
        assert np.allclose(a["gains_bgr"], b["gains_bgr"], rtol=0.02, atol=0.02)

    def test_calibrate_image_reports_backend(self, card_and_H):
        img, _ = card_and_H
        result = calibrate_image(img)
        assert result["backend"] in ("numba", "numpy")
        if HAS_NUMBA:
            assert result["backend"] == "numba"


class TestLatency:
    @pytest.mark.benchmark
    def test_numba_post_detect_under_1ms(self, card_and_H):
        if not HAS_NUMBA:
            pytest.skip("numba not installed")
        img, M = card_and_H
        warmup()
        stats = benchmark_post_detect_uint8(
            img, M, out_w=820, out_h=360, repeats=40, use_numba=True
        )
        assert stats["backend"] == "numba"
        # Primary target: median post-detect latency < 1 ms on 820×360
        assert stats["median_ms"] < 1.0, (
            f"post-detect median {stats['median_ms']:.3f} ms exceeds 1.0 ms budget "
            f"(min={stats['min_ms']:.3f}, mean={stats['mean_ms']:.3f})"
        )

    @pytest.mark.benchmark
    def test_numpy_fallback_benchmark_runs(self, card_and_H):
        img, M = card_and_H
        stats = benchmark_post_detect_uint8(
            img, M, out_w=820, out_h=360, repeats=5, use_numba=False
        )
        assert stats["backend"] == "numpy"
        assert stats["median_ms"] > 0.0
        # Fallback is not required to be <1ms; just ensure it finishes quickly enough for CI
        assert stats["median_ms"] < 100.0

    def test_numba_available_consistent(self):
        assert numba_available() is HAS_NUMBA
