"""Physics-Based Optical & Audio-Visual Material Fingerprinting (Zero-AI).

Combines Fresnel dielectric/metallic specular reflectance separation in linear RGB
space with acoustic tap resonance (FFT spectral centroid & envelope decay) to
determine surface wetness and material composition deterministically.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class MaterialSignature:
    dominant_class: str
    wetness_index: float
    specular_ratio: float
    metallic_index: float
    organic_index: float
    diffuse_roughness: float


@dataclass
class AudioVisualMaterialResult:
    fused_class: str
    optical_class: str
    acoustic_class: str
    spectral_centroid_hz: float
    ringing_decay_ms: float
    wetness_index: float
    confidence: float


def estimate_material_signature(srgb_or_linear: np.ndarray, is_linear: bool = False) -> MaterialSignature:
    """Extract physical surface reflectance and wetness metrics from an HxWx3 RGB patch."""
    arr = np.asarray(srgb_or_linear, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("Expected HxWx3 RGB array")
    if arr.max() > 1.5:
        arr = arr / 255.0
    lin = np.clip(arr[..., :3], 0.0, 1.0) if is_linear else np.power(np.clip(arr[..., :3], 0.0, 1.0), 2.2)

    lum = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    max_c = np.max(lin, axis=-1)
    min_c = np.min(lin, axis=-1)
    chroma = max_c - min_c
    sat = chroma / np.maximum(max_c, 1e-4)

    # Specular reflection pixels: locally bright outliers above median diffuse base
    med_lum = float(np.median(lum))
    spec_thresh = max(med_lum * 1.65, 0.25)
    spec_mask = lum > spec_thresh
    specular_ratio = float(np.mean(spec_mask))

    # Fresnel Law: Dielectrics (water/glass) reflect uncolored light (low saturation);
    # Conductors (metals) tint specular highlights with base chromaticity.
    if np.any(spec_mask):
        highlight_sat = float(np.mean(sat[spec_mask]))
    else:
        highlight_sat = 0.0

    metallic_index = float(np.clip((specular_ratio / 0.15) * (highlight_sat / 0.25), 0.0, 1.0)) if specular_ratio > 0.02 else 0.0

    # Surface wetness: water film creates sharp high-gradient dielectric glints over a darkened diffuse base
    gy, gx = np.gradient(lum)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    sharp_glints = float(np.mean(grad_mag > (np.mean(grad_mag) * 3.0 + 1e-4)))
    dielectric_spec = specular_ratio * (1.0 - metallic_index)
    # Angstrom / Twomey wet-surface darkening: water film lowers diffuse base albedo while creating specular glints
    diffuse_darkening = float(np.clip((0.12 - min(med_lum, 0.12)) / 0.12, 0.0, 1.0)) if dielectric_spec > 0.02 else 0.0
    wetness_index = float(np.clip(3.0 * dielectric_spec + 3.0 * sharp_glints + 0.35 * diffuse_darkening, 0.0, 1.0))

    # Subsurface organic pigment signature (chlorophyll / warm organic absorption)
    rg_excess = float(
        np.mean(np.maximum(0.0, lin[..., 1] - 0.85 * lin[..., 2]) + np.maximum(0.0, lin[..., 0] - 0.90 * lin[..., 2]))
    )
    organic_index = float(np.clip(rg_excess * 2.2 * (1.0 - metallic_index), 0.0, 1.0))
    diffuse_roughness = float(np.clip(np.std(grad_mag) * 8.5, 0.0, 1.0))

    if metallic_index > 0.45:
        dom = "METALLIC_SPECULAR"
    elif wetness_index > 0.45:
        dom = "WET_SURFACE"
    elif organic_index > 0.38:
        dom = "ORGANIC_SUBSURFACE"
    else:
        dom = "DRY_MATTE"

    return MaterialSignature(
        dominant_class=dom,
        wetness_index=wetness_index,
        specular_ratio=specular_ratio,
        metallic_index=metallic_index,
        organic_index=organic_index,
        diffuse_roughness=diffuse_roughness,
    )


def analyze_acoustic_tap(audio_samples: np.ndarray, sample_rate: int = 44100) -> tuple[str, float, float]:
    """Compute physical acoustic tap resonance (FFT spectral centroid & envelope ringing decay)."""
    sig = np.asarray(audio_samples, dtype=np.float32).flatten()
    if sig.size < 64:
        return "UNKNOWN_ACOUSTIC", 0.0, 0.0
    sig = sig - np.mean(sig)
    peak = float(np.max(np.abs(sig)))
    if peak < 1e-5:
        return "SILENT", 0.0, 0.0
    sig = sig / peak

    spectrum = np.abs(np.fft.rfft(sig * np.hanning(sig.size)))
    freqs = np.fft.rfftfreq(sig.size, d=1.0 / sample_rate)
    centroid_hz = float(np.sum(freqs * spectrum) / (float(np.sum(spectrum)) + 1e-8))

    kernel = max(1, int(sample_rate * 0.002))
    smooth_env = np.convolve(np.abs(sig), np.ones(kernel) / kernel, mode="same")
    above = np.where(smooth_env > 0.15)[0]
    decay_ms = float((above[-1] - above[0]) / sample_rate * 1000.0) if above.size > 1 else 0.0

    if centroid_hz > 2200.0 and decay_ms > 18.0:
        ac_class = "METALLIC_OR_GLASS"
    elif centroid_hz > 700.0:
        ac_class = "WOOD_OR_POLYMER"
    else:
        ac_class = "SOFT_OR_ORGANIC"

    return ac_class, centroid_hz, decay_ms


def fuse_audiovisual_material(
    srgb_or_linear: np.ndarray,
    audio_samples: np.ndarray,
    sample_rate: int = 44100,
    is_linear: bool = False,
) -> AudioVisualMaterialResult:
    """Fuse optical Fresnel reflectance with acoustic tap resonance."""
    opt = estimate_material_signature(srgb_or_linear, is_linear=is_linear)
    ac_class, centroid_hz, decay_ms = analyze_acoustic_tap(audio_samples, sample_rate=sample_rate)

    if ac_class in ("SILENT", "UNKNOWN_ACOUSTIC"):
        fused, conf = opt.dominant_class, 0.65
    elif opt.dominant_class == "METALLIC_SPECULAR" and ac_class == "METALLIC_OR_GLASS":
        fused, conf = "METALLIC_RESONANT", 0.95
    elif opt.dominant_class == "WET_SURFACE":
        fused, conf = f"WET_{ac_class}", 0.88
    elif ac_class == "WOOD_OR_POLYMER":
        fused, conf = "HARD_WOOD_OR_POLYMER", 0.84
    elif ac_class == "SOFT_OR_ORGANIC" or opt.dominant_class == "ORGANIC_SUBSURFACE":
        fused, conf = "SOFT_ORGANIC_MATTE", 0.82
    else:
        fused, conf = f"{opt.dominant_class}_{ac_class}", 0.78

    return AudioVisualMaterialResult(
        fused_class=fused,
        optical_class=opt.dominant_class,
        acoustic_class=ac_class,
        spectral_centroid_hz=centroid_hz,
        ringing_decay_ms=decay_ms,
        wetness_index=opt.wetness_index,
        confidence=conf,
    )
