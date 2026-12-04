from __future__ import annotations
import numpy as np
from .profiles import SensorProfile


def apply_color_only(
    image: np.ndarray,
    profile: SensorProfile,
    input_is_srgb: bool = True,
    output_srgb: bool = True,
) -> np.ndarray:
    """
    Decoupled radiometric & colorimetric pipeline (bypasses geometric ArUco/homography).
    Applies sensor white-balance gains and 3x3 CCM in linear light space.
    """
    is_uint8 = image.dtype == np.uint8
    img = image.astype(np.float64) / (255.0 if is_uint8 else 1.0)

    if input_is_srgb:
        img = np.power(np.clip(img, 0.0, 1.0), profile.gamma)

    wb = profile.get_wb_array()
    ccm = profile.get_ccm_array()

    balanced = img * wb
    h, w, c = balanced.shape
    corrected = (balanced.reshape(-1, 3) @ ccm.T).reshape(h, w, c)
    corrected = np.clip(corrected, 0.0, 1.0)

    if output_srgb:
        corrected = np.power(corrected, 1.0 / profile.gamma)

    if is_uint8:
        return np.clip(corrected * 255.0, 0, 255).astype(np.uint8)
    return corrected.astype(np.float32)
