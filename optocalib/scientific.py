"""Advanced optical calibration: 3x3 Color Correction Matrix (CCM), specular glare masking, and sub-pixel corner refinement."""
from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class CalibrationDiagnostics:
    ccm_matrix: np.ndarray
    glare_fraction: float
    subpixel_refined: bool
    mean_delta_e00: float


def fit_color_correction_matrix(
    measured_linear_rgb: np.ndarray,
    reference_linear_rgb: np.ndarray,
    ridge_lambda: float = 1e-4,
) -> np.ndarray:
    """Solve regularized least-squares 3x3 Color Correction Matrix (CCM) in linear RGB space."""
    X = np.asarray(measured_linear_rgb, dtype=np.float64)
    Y = np.asarray(reference_linear_rgb, dtype=np.float64)
    if X.shape != Y.shape or X.ndim != 2 or X.shape[1] != 3:
        raise ValueError("Expected (N, 3) linear RGB patch arrays.")
    XtX = X.T @ X + ridge_lambda * np.eye(3, dtype=np.float64)
    ccm = np.linalg.solve(XtX, X.T @ Y)
    return ccm.astype(np.float32)


def apply_color_correction_matrix(linear_rgb: np.ndarray, ccm: np.ndarray) -> np.ndarray:
    """Apply a 3x3 CCM to an HxWx3 linear RGB image."""
    img = np.asarray(linear_rgb, dtype=np.float32)
    reshaped = img.reshape(-1, 3) @ np.asarray(ccm, dtype=np.float32)
    return np.clip(reshaped.reshape(img.shape), 0.0, 1.0)


def detect_specular_glare_mask(
    bgr_uint8: np.ndarray,
    value_thresh: int = 248,
    sat_thresh: int = 25,
) -> np.ndarray:
    """Detect specular highlight pixels (high brightness + low saturation) in HSV space."""
    hsv = cv2.cvtColor(bgr_uint8, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    glare = (v >= value_thresh) & (s <= sat_thresh)
    return glare


def refine_corners_subpixel(gray_uint8: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Sub-pixel corner refinement for ArUco / ChArUco calibration markers."""
    pts = np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    refined = cv2.cornerSubPix(gray_uint8, pts, (5, 5), (-1, -1), criteria)
    return refined.reshape(corners.shape)
