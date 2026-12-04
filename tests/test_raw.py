"""Unit tests for 16-bit linear RAW helpers."""

import numpy as np
import pytest

from optocalib.raw import (
    apply_linear_gains,
    linear_to_uint16,
    linear_to_uint8,
    load_raw,
    normalize_sensor,
)


class TestNormalizeSensor:
    def test_uint16_full_scale(self):
        raw = np.array([0, 32768, 65535], dtype=np.uint16)
        lin = normalize_sensor(raw)
        assert lin.dtype == np.float32
        assert lin[0] == pytest.approx(0.0)
        assert lin[1] == pytest.approx(32768 / 65535, abs=1e-5)
        assert lin[2] == pytest.approx(1.0)

    def test_black_and_white_level(self):
        raw = np.array([64, 1064, 2064], dtype=np.uint16)
        lin = normalize_sensor(raw, black_level=64, white_level=2064)
        assert lin[0] == pytest.approx(0.0)
        assert lin[1] == pytest.approx(0.5)
        assert lin[2] == pytest.approx(1.0)

    def test_uint8(self):
        raw = np.array([0, 255], dtype=np.uint8)
        lin = normalize_sensor(raw)
        assert lin[0] == 0.0 and lin[1] == 1.0

    def test_float_passthrough(self):
        raw = np.array([0.0, 0.25, 1.0], dtype=np.float32)
        lin = normalize_sensor(raw)
        assert np.allclose(lin, raw)

    def test_invalid_levels(self):
        with pytest.raises(ValueError):
            normalize_sensor(np.array([1], dtype=np.uint16), black_level=100, white_level=50)

    def test_no_clip(self):
        raw = np.array([300], dtype=np.uint16)
        lin = normalize_sensor(raw, white_level=255, clip=False)
        assert lin[0] > 1.0


class TestGainsAndEncode:
    def test_apply_gains(self):
        img = np.ones((2, 2, 3), dtype=np.float32) * 0.2
        out = apply_linear_gains(img, np.array([2.0, 1.0, 0.5]))
        assert out[0, 0, 0] == pytest.approx(0.4)
        assert out[0, 0, 1] == pytest.approx(0.2)
        assert out[0, 0, 2] == pytest.approx(0.1)

    def test_gains_clip(self):
        img = np.ones((1, 1, 3), dtype=np.float32) * 0.8
        out = apply_linear_gains(img, np.array([2.0, 2.0, 2.0]), clip=True)
        assert np.all(out <= 1.0)

    def test_linear_to_uint8_white(self):
        white = np.ones((2, 2, 3), dtype=np.float32)
        u8 = linear_to_uint8(white)
        assert u8.dtype == np.uint8
        assert np.all(u8 == 255)

    def test_linear_to_uint16_white(self):
        white = np.ones((1, 1, 3), dtype=np.float32)
        u16 = linear_to_uint16(white)
        assert u16.dtype == np.uint16
        assert np.all(u16 == 65535)

    def test_display_referred_encode(self):
        mid = np.full((1, 1, 3), 0.5, dtype=np.float32)
        u8 = linear_to_uint8(mid, assume_linear=False)
        assert u8[0, 0, 0] == 128 or u8[0, 0, 0] == 127


class TestLoadRaw:
    def test_ndarray_bgr(self):
        arr = np.full((8, 8, 3), 1000, dtype=np.uint16)
        linear, meta = load_raw(arr, black_level=0, white_level=65535)
        assert linear.shape == (8, 8, 3)
        assert meta["source"] == "ndarray"
        assert 0.0 < linear.mean() < 1.0

    def test_rejects_bayer(self):
        with pytest.raises(ValueError, match="Bayer"):
            load_raw(np.zeros((16, 16), dtype=np.uint16))

    def test_file_path_requires_rawpy_or_loads(self, tmp_path):
        fake = tmp_path / "missing.dng"
        fake.write_bytes(b"not-a-real-raw")
        try:
            import rawpy  # noqa: F401
        except ImportError:
            with pytest.raises(ImportError, match="rawpy"):
                load_raw(str(fake))
        else:
            with pytest.raises(Exception):
                # rawpy present but file is invalid
                load_raw(str(fake))
