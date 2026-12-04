from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class PolarizationResult:
    diffuse_subsurface: np.ndarray   # Cross-polarized component (surface glare removed)
    specular_surface: np.ndarray     # Pure surface reflection / gloss component
    specular_ratio_map: np.ndarray   # Spatial glare intensity ratio [0, 1]
    mean_glare_fraction: float


def decompose_polarization(
    parallel_img: np.ndarray,
    cross_img: np.ndarray,
    cross_leakage_factor: float = 1.0,
) -> PolarizationResult:
    """
    Decomposes parallel-polarized (I_par) and cross-polarized (I_cross) captures
    into pure surface specular reflection and subsurface diffuse radiance.
    """
    par = np.asarray(parallel_img, dtype=np.float64)
    crs = np.asarray(cross_img, dtype=np.float64)

    if par.shape != crs.shape:
        raise ValueError(f"Shape mismatch: parallel {par.shape} vs cross {crs.shape}")

    is_uint8 = parallel_img.dtype == np.uint8
    scale = 255.0 if is_uint8 else 1.0

    par_norm = par / scale
    crs_norm = crs / scale

    specular = np.maximum(0.0, par_norm - cross_leakage_factor * crs_norm)
    diffuse = np.clip(crs_norm, 0.0, 1.0)

    total_energy = np.maximum(par_norm, 1e-6)
    ratio_map = np.clip(specular / total_energy, 0.0, 1.0)
    mean_fraction = float(np.mean(ratio_map))

    if is_uint8:
        diffuse_out = np.clip(diffuse * 255.0, 0, 255).astype(np.uint8)
        specular_out = np.clip(specular * 255.0, 0, 255).astype(np.uint8)
    else:
        diffuse_out = diffuse.astype(np.float32)
        specular_out = specular.astype(np.float32)

    return PolarizationResult(
        diffuse_subsurface=diffuse_out,
        specular_surface=specular_out,
        specular_ratio_map=ratio_map.astype(np.float32),
        mean_glare_fraction=mean_fraction,
    )
