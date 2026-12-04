"""Integration / API tests for calibrate_image, calibrate_raw, measure_roi_lab."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from optocalib import (
    calibrate_image,
    calibrate_raw,
    generate_calibration_card,
    measure_roi_lab,
)
from optocalib.colorimetry import delta_e00, delta_e76, mean_lab


@pytest.fixture
def calibration_card(tmp_path):
    path = str(tmp_path / "card.png")
    generate_calibration_card(path)
    img = cv2.imread(path)
    assert img is not None
    return img, path


class TestGenerateCard:
    def test_writes_file(self, tmp_path):
        path = str(tmp_path / "mat.png")
        out = generate_calibration_card(path, width=820, height=360)
        assert out == path
        assert Path(path).is_file()
        img = cv2.imread(path)
        assert img.shape == (360, 820, 3)


class TestCalibrateImageLegacyAPI:
    """Existing uint8 API must keep working with the same return keys."""

    REQUIRED_KEYS = {
        "image",
        "aruco_locked",
        "delta_e_before",
        "delta_e_after",
        "gains_bgr",
    }

    def test_return_shape_and_keys(self, calibration_card):
        img, _ = calibration_card
        result = calibrate_image(img)
        assert self.REQUIRED_KEYS.issubset(result.keys())
        assert result["image"].dtype == np.uint8
        assert result["image"].shape == (360, 820, 3)
        assert isinstance(result["aruco_locked"], (bool, np.bool_))
        assert len(result["gains_bgr"]) == 3

    def test_new_ciede2000_keys(self, calibration_card):
        img, _ = calibration_card
        result = calibrate_image(img)
        assert "delta_e00_before" in result
        assert "delta_e00_after" in result
        assert "lab_ref_after" in result
        assert set(result["lab_ref_after"]) == {"L", "a", "b"}

    def test_aruco_lock_on_generated_card(self, calibration_card):
        img, _ = calibration_card
        result = calibrate_image(img)
        assert result["aruco_locked"] is True

    def test_delta_e_improves_on_tint(self, calibration_card):
        img, _ = calibration_card
        tinted = img.copy()
        # Warm cast: boost red, cut blue (BGR)
        tinted = np.clip(tinted.astype(np.float32) * np.array([0.7, 1.0, 1.25], dtype=np.float32), 0, 255).astype(
            np.uint8
        )
        result = calibrate_image(tinted)
        assert result["delta_e_after"] <= result["delta_e_before"]
        assert result["delta_e00_after"] <= result["delta_e00_before"]

    def test_no_markers_still_returns(self):
        blank = np.full((400, 800, 3), 180, dtype=np.uint8)
        result = calibrate_image(blank)
        assert result["aruco_locked"] is False
        assert result["image"].shape[0] == 360
        assert result["image"].shape[1] == 820

    def test_rejects_bad_input(self):
        with pytest.raises(ValueError):
            calibrate_image(np.zeros((10, 10), dtype=np.uint8))

    def test_metrics_are_true_cie(self, calibration_card):
        """delta_e_* must match recomputed CIE ΔE₇₆ / ΔE₀₀, not OpenCV-Lab Euclidean."""
        img, _ = calibration_card
        result = calibrate_image(img)
        x1, y1, x2, y2 = (35, 85, 95, 275)
        lab = mean_lab(result["image"][y1:y2, x1:x2])
        target = mean_lab(np.full((1, 1, 3), 240, dtype=np.uint8))

        assert result["delta_e_after"] == pytest.approx(delta_e76(lab, target), abs=0.05)
        assert result["delta_e00_after"] == pytest.approx(delta_e00(lab, target), abs=0.05)


class TestMeasureRoiLab:
    def test_white_near_d65(self):
        white = np.full((50, 50, 3), 255, dtype=np.uint8)
        lab = measure_roi_lab(white, (0, 0, 50, 50))
        assert lab["L"] == pytest.approx(100.0, abs=0.2)
        assert abs(lab["a"]) < 0.5
        assert abs(lab["b"]) < 0.5

    def test_black(self):
        black = np.zeros((20, 20, 3), dtype=np.uint8)
        lab = measure_roi_lab(black, (0, 0, 20, 20))
        assert lab["L"] == pytest.approx(0.0, abs=0.1)

    def test_linear_float_roi(self):
        linear = np.ones((30, 30, 3), dtype=np.float32)
        lab = measure_roi_lab(linear, (5, 5, 25, 25))
        assert lab["L"] == pytest.approx(100.0, abs=0.2)

    def test_empty_roi(self):
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        with pytest.raises(ValueError):
            measure_roi_lab(img, (5, 5, 5, 5))

    def test_not_opencv_scaled_lab(self):
        """Legacy code returned L = L8*100/255; pure mid-gray should be ~53.4 CIE L*, not ~50."""
        gray = np.full((10, 10, 3), 128, dtype=np.uint8)
        lab = measure_roi_lab(gray, (0, 0, 10, 10))
        # sRGB 128 → linear → L* is approximately 53.9, not 128*100/255≈50.2
        assert lab["L"] == pytest.approx(53.9, abs=1.0)


class TestCalibrateRaw:
    def _make_tinted_u16_card(self, card_u8: np.ndarray) -> np.ndarray:
        """Upscale uint8 card to uint16 with a blue cast and black pedestal."""
        linearish = card_u8.astype(np.float32) / 255.0
        # Apply tint in "linear" domain then quantize to uint16 with black level
        tinted = linearish * np.array([1.2, 1.0, 0.75], dtype=np.float32)  # BGR boost blue
        tinted = np.clip(tinted, 0, 1)
        black, white = 64.0, 40000.0
        u16 = (tinted * (white - black) + black).astype(np.uint16)
        return u16

    def test_uint16_path_keys(self, calibration_card):
        img, _ = calibration_card
        raw = self._make_tinted_u16_card(img)
        result = calibrate_raw(raw, color_order="BGR", black_level=64, white_level=40000)
        assert result["image"].dtype == np.uint8
        assert result["image_linear"].dtype == np.float32
        assert result["image_linear"].shape == result["image"].shape
        assert 0.0 <= float(result["image_linear"].max()) <= 1.0 + 1e-5
        assert result["bit_depth"] == 16
        assert "delta_e00_after" in result
        assert result["aruco_locked"] is True

    def test_delta_e_improves(self, calibration_card):
        img, _ = calibration_card
        raw = self._make_tinted_u16_card(img)
        result = calibrate_raw(raw, color_order="BGR", black_level=64, white_level=40000)
        assert result["delta_e_after"] < result["delta_e_before"]
        assert result["delta_e00_after"] < result["delta_e00_before"]

    def test_calibrate_image_routes_uint16(self, calibration_card):
        img, _ = calibration_card
        raw = np.clip(img.astype(np.uint16) * 256, 0, 65535).astype(np.uint16)
        result = calibrate_image(raw)
        assert "image_linear" in result
        assert result["image"].dtype == np.uint8

    def test_rgb_color_order(self, calibration_card):
        img, _ = calibration_card
        # Card is BGR from cv2; convert to RGB uint16
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        u16 = (rgb.astype(np.float32) / 255.0 * 65535).astype(np.uint16)
        result = calibrate_raw(u16, color_order="RGB")
        assert result["aruco_locked"] is True
        assert result["meta"]["color_order"] == "RGB"

    def test_linear_ref_near_white(self, calibration_card):
        img, _ = calibration_card
        raw = self._make_tinted_u16_card(img)
        result = calibrate_raw(
            raw, color_order="BGR", black_level=64, white_level=40000, target_linear=1.0
        )
        lab = result["lab_ref_after"]
        assert lab["L"] > 90.0
        assert abs(lab["a"]) < 5.0
        assert abs(lab["b"]) < 5.0
