import numpy as np
from numba import njit

@njit(fastmath=True)
def _fused_calibrate_to_nchw(
    img_hwc: np.ndarray,
    wb: np.ndarray,
    ccm: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray
) -> np.ndarray:
    """
    Numba JIT hızlandırmalı Tek Geçişli (Fused) AI Ön-İşleme Çekirdeği:
    1. Beyaz Dengesi (WB) + 3x3 Spektral Renk Matrisi (CCM) uygular.
    2. HWC -> NCHW (1, 3, H, W) tensör dizilimine dönüştürür.
    3. PyTorch / ONNX / TensorRT modellerinin beklediği kanal normalizasyonunu (mean/std) tek döngüde yapar.
    """
    h, w, _ = img_hwc.shape
    out = np.empty((1, 3, h, w), dtype=np.float32)
    inv_255 = 1.0 / 255.0

    for y in range(h):
        for x in range(w):
            r = img_hwc[y, x, 0] * inv_255 * wb[0]
            g = img_hwc[y, x, 1] * inv_255 * wb[1]
            b = img_hwc[y, x, 2] * inv_255 * wb[2]

            cr = ccm[0, 0] * r + ccm[0, 1] * g + ccm[0, 2] * b
            cg = ccm[1, 0] * r + ccm[1, 1] * g + ccm[1, 2] * b
            cb = ccm[2, 0] * r + ccm[2, 1] * g + ccm[2, 2] * b

            cr = 0.0 if cr < 0.0 else (1.0 if cr > 1.0 else cr)
            cg = 0.0 if cg < 0.0 else (1.0 if cg > 1.0 else cg)
            cb = 0.0 if cb < 0.0 else (1.0 if cb > 1.0 else cb)

            out[0, 0, y, x] = (cr - mean[0]) / std[0]
            out[0, 1, y, x] = (cg - mean[1]) / std[1]
            out[0, 2, y, x] = (cb - mean[2]) / std[2]
    return out

def prepare_ai_tensor(
    frame_rgb: np.ndarray,
    ccm: np.ndarray | None = None,
    wb_gains: np.ndarray | None = None,
    norm_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    norm_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> np.ndarray:
    """
    Ham kamera karesini doğrudan PyTorch / ONNX / TensorRT sinir ağı girişine hazırlar.
    Çıktı formatı: Contiguous float32 NCHW tensor (1, 3, H, W).
    """
    if ccm is None:
        ccm = np.array([[1.14, -0.09, -0.05], [-0.06, 1.12, -0.06], [-0.04, -0.12, 1.16]], dtype=np.float32)
    if wb_gains is None:
        wb_gains = np.array([1.15, 1.00, 0.88], dtype=np.float32)

    img = np.ascontiguousarray(frame_rgb, dtype=np.float32)
    return _fused_calibrate_to_nchw(
        img,
        np.asarray(wb_gains, dtype=np.float32),
        np.asarray(ccm, dtype=np.float32),
        np.asarray(norm_mean, dtype=np.float32),
        np.asarray(norm_std, dtype=np.float32)
    )
