from .core import calibrate_image, calibrate_raw, measure_roi_lab, detect_homography
from .generator import generate_calibration_card
from .colorimetry import delta_e00, delta_e76, bgr_to_lab
from .raw import normalize_sensor, load_raw
from .accelerate import (
    numba_available,
    warmup,
    post_detect_uint8,
    post_detect_linear,
    benchmark_post_detect_uint8,
)

__version__ = "0.9.5"
__all__ = [
    "calibrate_image",
    "calibrate_raw",
    "measure_roi_lab",
    "detect_homography",
    "generate_calibration_card",
    "delta_e00",
    "delta_e76",
    "bgr_to_lab",
    "normalize_sensor",
    "load_raw",
    "numba_available",
    "warmup",
    "post_detect_uint8",
    "post_detect_linear",
    "benchmark_post_detect_uint8",
]

from optocalib.scientific import (
    CalibrationDiagnostics,
    fit_color_correction_matrix,
    apply_color_correction_matrix,
    detect_specular_glare_mask,
    refine_corners_subpixel,
)

from optocalib.api import (
    OptoCalibError,
    MarkersNotFound,
    InvalidRawLevels,
    BootstrapCI,
    CalibrationResult,
    bootstrap_delta_e_ci,
    validate_raw_levels,
    calibrate_typed,
)
from .profiles import SensorProfile, DriftRecord
from .polarization import decompose_polarization, PolarizationResult
from .spectral_fidelity import audit_spectral_fidelity, ciede2000_batch, BandFidelityReport
from .pipeline import apply_color_only

from .low_light import recover_photon_starved_color

from optocalib.material import (
    AudioVisualMaterialResult,
    MaterialSignature,
    analyze_acoustic_tap,
    estimate_material_signature,
    fuse_audiovisual_material,
)
