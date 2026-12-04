import numpy as np
import pytest
from optocalib.api import (
    OptoCalibError,
    MarkersNotFound,
    InvalidRawLevels,
    CalibrationResult,
    BootstrapCI,
    bootstrap_delta_e_ci,
    validate_raw_levels,
    calibrate_typed,
)


def test_bootstrap_ci_and_cv():
    samples = np.array([0.82, 0.79, 0.85, 0.81, 0.80], dtype=np.float64)
    ci = bootstrap_delta_e_ci(samples, n_boot=300, seed=1)
    assert isinstance(ci, BootstrapCI)
    assert ci.ci_low <= ci.mean <= ci.ci_high
    assert 0.0 <= ci.cv_percent < 10.0


def test_validate_raw_levels_raises():
    with pytest.raises(InvalidRawLevels):
        validate_raw_levels(np.array([-1, 100], dtype=np.int32))
    with pytest.raises(InvalidRawLevels):
        validate_raw_levels(np.array([0, 70000], dtype=np.int32), max_adu=65535)


def test_calibrate_typed_strict_raises_when_no_markers():
    blank = np.zeros((120, 120, 3), dtype=np.uint8)
    with pytest.raises(MarkersNotFound):
        calibrate_typed(blank, strict=True)
