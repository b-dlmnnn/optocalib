"""Typed public API, custom domain exceptions, bootstrap confidence intervals, and structured logging."""
from __future__ import annotations
from dataclasses import dataclass, field
import logging
import numpy as np
import optocalib

logger = logging.getLogger("optocalib")


class OptoCalibError(Exception):
    """Base exception for all OptoCalib errors."""


class MarkersNotFound(OptoCalibError):
    """Raised when required ArUco/ChArUco calibration markers cannot be detected."""


class InvalidRawLevels(OptoCalibError):
    """Raised when 16-bit/linear RAW sensor values are out of valid physical bounds."""


@dataclass(frozen=True)
class BootstrapCI:
    mean: float
    ci_low: float
    ci_high: float
    cv_percent: float


@dataclass(frozen=True)
class CalibrationResult:
    image: np.ndarray
    aruco_locked: bool
    delta_e00_before: float
    delta_e00_after: float
    backend: str
    version: str = field(default_factory=lambda: optocalib.__version__)
    ci_delta_e00: BootstrapCI | None = None


def bootstrap_delta_e_ci(
    delta_e_samples: np.ndarray,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapCI:
    """Compute bootstrap confidence interval and coefficient of variation (CV%) for ΔE measurements."""
    arr = np.asarray(delta_e_samples, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("delta_e_samples must not be empty.")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = arr[idx].mean(axis=1)
    low = float(np.percentile(boot_means, 100 * (alpha / 2.0)))
    high = float(np.percentile(boot_means, 100 * (1.0 - alpha / 2.0)))
    mean_val = float(arr.mean())
    cv = float((arr.std(ddof=1) / mean_val * 100.0) if (arr.size > 1 and mean_val > 1e-12) else 0.0)
    return BootstrapCI(mean=mean_val, ci_low=low, ci_high=high, cv_percent=cv)


def validate_raw_levels(raw: np.ndarray, max_adu: int = 65535) -> None:
    """Validate linear RAW array bounds without silent failure."""
    arr = np.asarray(raw)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise InvalidRawLevels("RAW sensor buffer contains empty, NaN, or infinite values.")
    if float(arr.min()) < 0.0 or float(arr.max()) > float(max_adu):
        raise InvalidRawLevels(f"RAW levels out of [0, {max_adu}] range: min={arr.min()}, max={arr.max()}")


def calibrate_typed(bgr_uint8: np.ndarray, strict: bool = True) -> CalibrationResult:
    """Typed wrapper returning a CalibrationResult dataclass with structured logging."""
    logger.info("Running OptoCalib v%s calibration pipeline", optocalib.__version__)
    raw_res = optocalib.calibrate_image(bgr_uint8)
    locked = bool(raw_res.get("aruco_locked", False))
    if strict and not locked:
        raise MarkersNotFound("Required ArUco calibration markers were not detected in the frame.")
    return CalibrationResult(
        image=raw_res["image"],
        aruco_locked=locked,
        delta_e00_before=float(raw_res.get("delta_e00_before", raw_res.get("delta_e_before", 0.0))),
        delta_e00_after=float(raw_res.get("delta_e00_after", raw_res.get("delta_e_after", 0.0))),
        backend=str(raw_res.get("backend", "numpy")),
    )
