import numpy as np
import cv2

def align_multispectral_band(reference_gray: np.ndarray, target_band: np.ndarray) -> dict:
    """
    Sub-pixel registration between sequential spectral captures (e.g., RGB, UV, Cross-Polarized)
    using phase correlation and Euclidean motion refinement (ECC).
    """
    ref_f = reference_gray.astype(np.float32)
    tgt_f = target_band.astype(np.float32)

    shift, response = cv2.phaseCorrelate(ref_f, tgt_f)
    dx, dy = shift
    warp_matrix = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)

    try:
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5)
        _, warp_matrix = cv2.findTransformECC(ref_f, tgt_f, warp_matrix, cv2.MOTION_EUCLIDEAN, criteria)
    except cv2.error:
        pass

    h, w = reference_gray.shape[:2]
    aligned = cv2.warpAffine(target_band, warp_matrix, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    return {
        "aligned_band": aligned,
        "subpixel_shift_xy": (float(dx), float(dy)),
        "phase_correlation_confidence": float(response)
    }
