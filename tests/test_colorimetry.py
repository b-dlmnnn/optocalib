"""Unit tests for CIE Lab conversion and CIEDE2000."""

import numpy as np
import pytest

from optocalib.colorimetry import (
    D65_WHITE_LAB,
    bgr_to_lab,
    bgr_to_linear_rgb,
    delta_e00,
    delta_e76,
    linear_rgb_to_xyz,
    linear_to_srgb,
    mean_lab,
    srgb_to_linear,
    xyz_to_lab,
)


# Official CIEDE2000 test cases from Sharma, Wu, Dalal (Table I / dataset)
# https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/
# Sharma, Wu, Dalal official CIEDE2000 dataset (first 25 pairs)
CIEDE2000_CASES = [
    # (Lab1, Lab2, expected ΔE00)
    ((50.0000, 2.6772, -79.7751), (50.0000, 0.0000, -82.7485), 2.0425),
    ((50.0000, 3.1571, -77.2803), (50.0000, 0.0000, -82.7485), 2.8615),
    ((50.0000, 2.8361, -74.0200), (50.0000, 0.0000, -82.7485), 3.4412),
    ((50.0000, -1.3802, -84.2814), (50.0000, 0.0000, -82.7485), 1.0000),
    ((50.0000, -1.1848, -84.8006), (50.0000, 0.0000, -82.7485), 1.0000),
    ((50.0000, -0.9009, -85.5211), (50.0000, 0.0000, -82.7485), 1.0000),
    ((50.0000, 0.0000, 0.0000), (50.0000, -1.0000, 2.0000), 2.3669),
    ((50.0000, -1.0000, 2.0000), (50.0000, 0.0000, 0.0000), 2.3669),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0009), 7.1792),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0010), 7.1792),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0011), 7.2195),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0012), 7.2195),
    ((50.0000, -0.0010, 2.4900), (50.0000, 0.0009, -2.4900), 4.8045),
    ((50.0000, -0.0010, 2.4900), (50.0000, 0.0010, -2.4900), 4.8045),
    ((50.0000, -0.0010, 2.4900), (50.0000, 0.0011, -2.4900), 4.7461),
    ((50.0000, 2.5000, 0.0000), (50.0000, 0.0000, -2.5000), 4.3065),
    ((50.0000, 2.5000, 0.0000), (73.0000, 25.0000, -18.0000), 27.1492),
    ((50.0000, 2.5000, 0.0000), (61.0000, -5.0000, 29.0000), 22.8977),
    ((50.0000, 2.5000, 0.0000), (56.0000, -27.0000, -3.0000), 31.9030),
    ((50.0000, 2.5000, 0.0000), (58.0000, 24.0000, 15.0000), 19.4535),
    ((50.0000, 2.5000, 0.0000), (50.0000, 3.1736, 0.5854), 1.0000),
    ((50.0000, 2.5000, 0.0000), (50.0000, 3.2972, 0.0000), 1.0000),
    ((50.0000, 2.5000, 0.0000), (50.0000, 1.8634, 0.5757), 1.0000),
    ((50.0000, 2.5000, 0.0000), (50.0000, 3.2592, 0.3350), 1.0000),
    ((50.0000, 2.5000, 0.0000), (50.0000, 0.0000, 0.0000), 3.4582),
]


class TestSRGBTransfer:
    def test_roundtrip_mid_gray(self):
        x = np.array([0.2, 0.5, 0.8])
        assert np.allclose(linear_to_srgb(srgb_to_linear(x)), x, atol=1e-10)

    def test_black_white(self):
        assert np.allclose(srgb_to_linear([0.0, 1.0]), [0.0, 1.0])
        assert np.allclose(linear_to_srgb([0.0, 1.0]), [0.0, 1.0])

    def test_linear_segment(self):
        # Below 0.04045, EOTF is x/12.92
        assert srgb_to_linear(np.array([0.04045])) == pytest.approx(0.04045 / 12.92)


class TestLabConversion:
    def test_d65_white_from_linear(self):
        white = np.array([1.0, 1.0, 1.0])
        lab = xyz_to_lab(linear_rgb_to_xyz(white)).reshape(3)
        assert lab[0] == pytest.approx(100.0, abs=0.05)
        assert lab[1] == pytest.approx(0.0, abs=0.05)
        assert lab[2] == pytest.approx(0.0, abs=0.05)

    def test_uint8_white_near_100(self):
        img = np.full((4, 4, 3), 255, dtype=np.uint8)
        lab = mean_lab(img)
        assert lab[0] == pytest.approx(100.0, abs=0.1)
        assert abs(lab[1]) < 0.1
        assert abs(lab[2]) < 0.1

    def test_uint8_black(self):
        img = np.zeros((2, 2, 3), dtype=np.uint8)
        lab = mean_lab(img)
        assert lab[0] == pytest.approx(0.0, abs=0.05)

    def test_bgr_channel_order(self):
        # Pure red in BGR is (0, 0, 255) → positive a*
        red = np.zeros((1, 1, 3), dtype=np.uint8)
        red[0, 0] = (0, 0, 255)
        lab = bgr_to_lab(red).reshape(3)
        assert lab[1] > 50  # strong +a*

        blue = np.zeros((1, 1, 3), dtype=np.uint8)
        blue[0, 0] = (255, 0, 0)
        lab_b = bgr_to_lab(blue).reshape(3)
        assert lab_b[2] < -50  # strong -b*

    def test_uint16_scales_like_uint8(self):
        u8 = np.full((2, 2, 3), 200, dtype=np.uint8)
        u16 = np.full((2, 2, 3), int(200 / 255 * 65535), dtype=np.uint16)
        assert np.allclose(mean_lab(u8), mean_lab(u16), atol=0.15)

    def test_d65_constant(self):
        assert list(D65_WHITE_LAB) == [100.0, 0.0, 0.0]


class TestDeltaE76:
    def test_identical_zero(self):
        lab = np.array([50.0, 10.0, -20.0])
        assert delta_e76(lab, lab) == pytest.approx(0.0)

    def test_euclidean(self):
        assert delta_e76([0, 0, 0], [3, 4, 0]) == pytest.approx(5.0)


class TestCIEDE2000:
    @pytest.mark.parametrize("lab1,lab2,expected", CIEDE2000_CASES)
    def test_sharma_dataset(self, lab1, lab2, expected):
        got = delta_e00(lab1, lab2)
        assert got == pytest.approx(expected, abs=0.0001)

    def test_symmetry(self):
        a = (50.0, 2.5, 0.0)
        b = (50.0, 0.0, -2.5)
        assert delta_e00(a, b) == pytest.approx(delta_e00(b, a), abs=1e-12)

    def test_identical_zero(self):
        assert delta_e00([70.0, -5.0, 12.0], [70.0, -5.0, 12.0]) == pytest.approx(0.0)

    def test_differs_from_de76_for_blues(self):
        # Classic case where ΔE00 and ΔE76 diverge
        lab1 = (50.0, 2.6772, -79.7751)
        lab2 = (50.0, 0.0000, -82.7485)
        assert abs(delta_e00(lab1, lab2) - delta_e76(lab1, lab2)) > 0.5


class TestBGRToLinear:
    def test_uint8_range(self):
        img = np.array([[[0, 128, 255]]], dtype=np.uint8)
        lin = bgr_to_linear_rgb(img)
        assert lin.shape == (1, 1, 3)
        assert lin[0, 0, 0] == pytest.approx(1.0)  # R from BGR
        assert 0.0 < lin[0, 0, 1] < 1.0
        assert lin[0, 0, 2] == pytest.approx(0.0)
