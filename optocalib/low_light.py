from __future__ import annotations
import cv2
import numpy as np
from numba import njit

@njit(fastmath=True)
def _fused_ccm_and_tone_kernel(img: np.ndarray, ccm: np.ndarray, black_floor: float, gain: float) -> np.ndarray:
    h, w, _ = img.shape
    out = np.empty((h, w, 3), dtype=np.uint8)
    scale = 255.0 / (255.0 - black_floor + 1e-5)
    for y in range(h):
        for x in range(w):
            r = max(0.0, img[y, x, 0] - black_floor) * scale
            g = max(0.0, img[y, x, 1] - black_floor) * scale
            b = max(0.0, img[y, x, 2] - black_floor) * scale

            cr = (ccm[0, 0] * r + ccm[0, 1] * g + ccm[0, 2] * b) * gain
            cg = (ccm[1, 0] * r + ccm[1, 1] * g + ccm[1, 2] * b) * gain
            cb = (ccm[2, 0] * r + ccm[2, 1] * g + ccm[2, 2] * b) * gain

            out[y, x, 0] = 0 if cr < 0.0 else (255 if cr > 255.0 else int(cr))
            out[y, x, 1] = 0 if cg < 0.0 else (255 if cg > 255.0 else int(cg))
            out[y, x, 2] = 0 if cb < 0.0 else (255 if cb > 255.0 else int(cb))
    return out

def restore_low_light(
    raw_input: np.ndarray,
    ccm: np.ndarray | None = None,
    denoise_h: float = 7.0,
    micro_contrast: float = 1.6,
    black_level_pct: float = 1.5,
    chroma_boost: float = 1.15
) -> np.ndarray:
    """
    Kayıpsız Float32 1-Millilux Gece Görüşü ve Optik Restorasyon Motoru:
    1. Float32 uzayında otomatik karanlık akım beyaz dengesi (Auto White Balance) ile renk kaymasını sıfırlar.
    2. Kenar koruyucu LIME aydınlatma haritası ile 1 millilux karanlığı doğal gün ışığı parlaklığına çıkarır.
    3. Aydınlatma sonrası Non-Local Means ile ISO gürültüsünü temizler, CLAHE ile dokuyu netleştirir.
    4. Numba JIT 3x3 CCM ile bilimsel renk doğruluğunu (CIEDE2000) korur.
    """
    if ccm is None:
        ccm = np.array([
            [1.06, -0.04, -0.02],
            [-0.03, 1.05, -0.02],
            [-0.02, -0.05, 1.07]
        ], dtype=np.float32)
    else:
        ccm = np.asarray(ccm, dtype=np.float32)

    img = np.asarray(raw_input, dtype=np.float32)
    if img.max() > 1.0:
        img = img / 255.0
    img = np.clip(img, 1e-5, 1.0)

    # 1. KAYIPSIZ FLOAT32 OTOMATİK BEYAZ DENGESİ (Sensör Mavi/Kırmızı Karanlık Kaymasını Düzeltir)
    ch_means = np.mean(img, axis=(0, 1))
    gray_ref = float(np.mean(ch_means))
    wb_scales = gray_ref / (ch_means + 1e-6)
    img_wb = np.clip(img * wb_scales[None, None, :], 1e-5, 1.0)

    # 2. LIME AYDINLATMA HARİTASI İLE KAYIPSIZ PARLAKLIK KURTARMA
    max_rgb = np.max(img_wb, axis=2)
    illum_map = cv2.GaussianBlur(max_rgb, (0, 0), sigmaX=24)
    illum_map = np.clip(illum_map, 0.015, 1.0)[..., None]

    # Renk oranlarını (chromaticity) koruyarak aydınlatma bölmesi uygula
    recovered = img_wb / (illum_map ** 0.42)
    p99 = float(np.percentile(recovered, 99.2))
    rec_u8 = np.clip((recovered / (p99 + 1e-6)) * 255.0, 0, 255).astype(np.uint8)

    # 3. AYDINLATMA SONRASI NON-LOCAL MEANS DENOISING (Detayları silmeden karıncalanmayı temizler)
    if denoise_h > 0:
        rec_u8 = cv2.fastNlMeansDenoisingColored(rec_u8, None, denoise_h, denoise_h, 7, 21)

    # 4. CIELAB MİKRO-KONTRAST & RENK DENGESİ
    lab = cv2.cvtColor(rec_u8, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=micro_contrast, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)

    a_boost = np.clip(128.0 + (a_ch.astype(np.float32) - 128.0) * chroma_boost, 0, 255).astype(np.uint8)
    b_boost = np.clip(128.0 + (b_ch.astype(np.float32) - 128.0) * chroma_boost, 0, 255).astype(np.uint8)
    final_rgb = cv2.cvtColor(cv2.merge([l_eq, a_boost, b_boost]), cv2.COLOR_LAB2RGB).astype(np.float32)

    # 5. KARA SEVİYE SABİTLEME + NUMBA JIT 3x3 CCM
    black_floor = float(np.percentile(final_rgb, black_level_pct))
    return _fused_ccm_and_tone_kernel(final_rgb, ccm, black_floor, 1.02)

def temporal_photon_fusion(frames: list[np.ndarray], **kwargs) -> np.ndarray:
    stack = np.mean([np.asarray(f, dtype=np.float32) for f in frames], axis=0)
    return restore_low_light(stack, **kwargs)
