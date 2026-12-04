import numpy as np
import cv2

try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

def _apply_gain_field_numpy(img_float: np.ndarray, gain_map: np.ndarray) -> np.ndarray:
    return np.clip(img_float * gain_map, 0.0, 1.0)

if HAS_NUMBA:
    @njit(parallel=True, fastmath=True)
    def _apply_gain_field_numba(img_float: np.ndarray, gain_map: np.ndarray) -> np.ndarray:
        h, w, c = img_float.shape
        out = np.empty_like(img_float)
        for y in prange(h):
            for x in range(w):
                for ch in range(c):
                    val = img_float[y, x, ch] * gain_map[y, x, ch]
                    if val < 0.0:
                        val = 0.0
                    elif val > 1.0:
                        val = 1.0
                    out[y, x, ch] = val
        return out

def normalize_spatial_illumination(image_bgr: np.ndarray, grid_size: tuple = (8, 8)) -> dict:
    """
    Corrects spatially-varying multi-light gradients and shadows across the frame
    using block-wise illuminant estimation and bicubic gain-field interpolation.
    """
    h, w = image_bgr.shape[:2]
    img_float = image_bgr.astype(np.float32) / 255.0
    gh, gw = grid_size
    local_gains = np.ones((gh, gw, 3), dtype=np.float32)

    step_y = max(1, h // gh)
    step_x = max(1, w // gw)

    for iy in range(gh):
        for ix in range(gw):
            y0, y1 = iy * step_y, min(h, (iy + 1) * step_y)
            x0, x1 = ix * step_x, min(w, (ix + 1) * step_x)
            patch = img_float[y0:y1, x0:x1]
            # Exclude specular glare (>0.95) and deep shadow (<0.05)
            lum = np.mean(patch, axis=2)
            valid = (lum > 0.05) & (lum < 0.95)
            if np.any(valid):
                p90 = np.percentile(patch[valid], 90, axis=0)
            else:
                p90 = np.mean(patch, axis=(0, 1)) + 1e-4
            target_neutral = float(np.mean(p90))
            local_gains[iy, ix] = np.clip(target_neutral / (p90 + 1e-4), 0.5, 2.0)

    gain_map = cv2.resize(local_gains, (w, h), interpolation=cv2.INTER_CUBIC)
    if HAS_NUMBA:
        rectified = _apply_gain_field_numba(img_float, gain_map)
        backend = "numba-parallel"
    else:
        rectified = _apply_gain_field_numpy(img_float, gain_map)
        backend = "numpy"

    return {
        "image": (rectified * 255.0).astype(np.uint8),
        "gain_field": gain_map,
        "illumination_uniformity_gain": float(np.std(local_gains)),
        "backend": backend
    }
