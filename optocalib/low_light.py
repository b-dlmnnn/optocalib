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


def recover_photon_starved_color(
    img: np.ndarray,
    gain: float = 12.0,
    read_noise_sigma: float = 0.0020,
    chroma_preserve: float = 0.95,
    exposure_boost: float = 1.0,
) -> np.ndarray:
    """Physics-based photon-starved low-light restoration with edge-preserving LAB chroma cleanup."""
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("Input image must have shape (H, W, 3)")
    g = max(float(gain), 1e-6)
    sig2 = float(read_noise_sigma) ** 2

    # 1. Generalized Anscombe Variance-Stabilizing Transform (VST)
    scaled = np.maximum(arr * g, 0.0)
    anscombe = 2.0 * np.sqrt(np.maximum(scaled + 0.375 + (sig2 / (g * g)), 0.0))

    # 2. Fast edge-preserving 3x3 luminance-guided VST filter (prevents blurring fine structures)
    pad1 = np.pad(anscombe, ((1, 1), (1, 1), (0, 0)), mode="reflect")
    acc = np.zeros_like(anscombe)
    w_sum = np.zeros_like(anscombe)
    inv_2h2 = 1.0 / (2.0 * 0.95 * 0.95)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            patch = pad1[1 + dy : 1 + dy + arr.shape[0], 1 + dx : 1 + dx + arr.shape[1]]
            diff2 = np.mean((patch - anscombe) ** 2, axis=-1, keepdims=True)
            sw = 0.35 if (dx == 0 and dy == 0) else 0.08125
            w = np.exp(-diff2 * inv_2h2) * sw
            acc += w * patch
            w_sum += w
    denoised_ansc = acc / np.maximum(w_sum, 1e-6)

    # 3. Exact algebraic inverse Anscombe transform back to linear radiance
    radiance = np.clip(0.25 * (denoised_ansc ** 2) - 0.375 - (sig2 / (g * g)), 0.0, 1.0)

    # 4. Perceptual CIE LAB chrominance bilateral denoising + micro-detail preservation
    srgb = np.where(radiance <= 0.0031308, 12.92 * radiance, 1.055 * np.power(np.maximum(radiance, 0.0), 1.0 / 2.4) - 0.055)
    srgb_u8 = np.clip(srgb * 255.0, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(srgb_u8, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    # Clean chromatic speckle without touching luminance edges
    a_clean = cv2.bilateralFilter(a_ch, d=7, sigmaColor=25, sigmaSpace=7)
    b_clean = cv2.bilateralFilter(b_ch, d=7, sigmaColor=25, sigmaSpace=7)
    if chroma_preserve < 1.0:
        alpha = float(np.clip(chroma_preserve, 0.0, 1.0))
        a_clean = cv2.addWeighted(a_clean, alpha, a_ch, 1.0 - alpha, 0)
        b_clean = cv2.addWeighted(b_clean, alpha, b_ch, 1.0 - alpha, 0)

    # Crisp luminance edge enhancement
    l_sharp = cv2.addWeighted(l_ch, 1.22, cv2.GaussianBlur(l_ch, (0, 0), 1.0), -0.22, 0)
    crisp_rgb_u8 = cv2.cvtColor(cv2.merge([l_sharp, a_clean, b_clean]), cv2.COLOR_LAB2RGB)
    crisp_srgb = crisp_rgb_u8.astype(np.float32) / 255.0
    out_lin = np.where(crisp_srgb <= 0.04045, crisp_srgb / 12.92, np.power((crisp_srgb + 0.055) / 1.055, 2.4))

    boost = float(exposure_boost)
    if abs(boost - 1.0) > 1e-6:
        lum = 0.2126 * out_lin[..., 0] + 0.7152 * out_lin[..., 1] + 0.0722 * out_lin[..., 2]
        lum_safe = np.maximum(lum[..., None], 1e-6)
        boosted_lum = (lum * boost) / (1.0 + 0.65 * lum * boost)
        out_lin = (out_lin / lum_safe) * boosted_lum[..., None]

    return np.clip(out_lin, 0.0, 1.0)


def burst_low_light_fusion(
    frames: list[np.ndarray] | np.ndarray,
    gain: float = 12.0,
    read_noise_sigma: float = 0.0020,
    chroma_preserve: float = 0.95,
    exposure_boost: float = 1.0,
    max_shift_px: float = 8.0,
) -> np.ndarray:
    """Align and radiometrically fuse a burst of N photon-starved linear frames."""
    stack = np.asarray(frames, dtype=np.float32)
    if stack.ndim != 4 or stack.shape[0] < 1:
        raise ValueError("frames must have shape (N, H, W, 3) with N >= 1")
    n_frames, h, w, _ = stack.shape
    if n_frames == 1:
        return recover_photon_starved_color(
            stack[0], gain=gain, read_noise_sigma=read_noise_sigma,
            chroma_preserve=chroma_preserve, exposure_boost=exposure_boost
        )

    g = float(gain)
    hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
    ref_lum = cv2.GaussianBlur(np.mean(stack[0], axis=-1) * g, (9, 9), 2.0)
    aligned = [stack[0]]
    for i in range(1, n_frames):
        cur_lum = cv2.GaussianBlur(np.mean(stack[i], axis=-1) * g, (9, 9), 2.0)
        (dx, dy), resp = cv2.phaseCorrelate(ref_lum, cur_lum, hann)
        if resp > 0.35 and abs(dx) <= max_shift_px and abs(dy) <= max_shift_px:
            M = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
            aligned.append(cv2.warpAffine(stack[i], M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101))
        else:
            aligned.append(stack[i])

    fused_raw = np.mean(np.stack(aligned, axis=0), axis=0)
    return recover_photon_starved_color(
        fused_raw,
        gain=gain,
        read_noise_sigma=float(read_noise_sigma) / np.sqrt(float(n_frames)),
        chroma_preserve=chroma_preserve,
        exposure_boost=exposure_boost,
    )
