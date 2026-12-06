from __future__ import annotations
"""
OptoCalib-Derm: Multispectral Dermatological Calibration & Chromophore Pipeline
Extension layer built on top of OptoCalib core for 3-channel skin imaging:
1. Hair & Occlusion Masking (DullRazor-inspired morphological + gradient gating)
2. Cross-Polarized Chromophore Decomposition (Beer-Lambert Erythema & Melanin)
3. Long-Wave UV (365nm) Porphyrin & Sebum Fluorescence Quantification
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
import cv2


@dataclass
class DermCalibrationReport:
    is_valid: bool
    rejection_reason: Optional[str]
    hair_occlusion_ratio: float
    erythema_index: float
    melanin_index: float
    porphyrin_foci_count: int
    sebum_fluorescence_mean: float
    confidence_score: float


class OptoCalibDermPipeline:
    """
    Deterministic dermatological calibration layer wrapping OptoCalib core.
    Prevents hair/shadow bias in longitudinal skin & nevus tracking.
    """

    def __init__(
        self,
        max_hair_occlusion: float = 0.25,
        white_reference_rgb: Tuple[float, float, float] = (245.0, 245.0, 245.0),
    ):
        self.max_hair_occlusion = max_hair_occlusion
        self.white_ref = np.array(white_reference_rgb, dtype=np.float32)

    def extract_hair_and_glare_mask(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Detects dark hairs (via multi-angle morphological black-hat) and
        residual specular glare pixels so they do not corrupt melanin/erythema scores.
        Returns:
            valid_skin_mask (uint8): 1 for clean skin/lesion, 0 for hair/glare
            occlusion_ratio (float): Fraction of excluded pixels
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

        # Multi-directional morphological black-hat to capture hairs at any angle
        hair_response = np.zeros_like(gray, dtype=np.float32)
        for angle in (0, 45, 90, 135):
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 1))
            rot_mat = cv2.getRotationMatrix2D((5, 0), angle, 1.0)
            rot_kernel = cv2.warpAffine(kernel, rot_mat, (11, 11))
            bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rot_kernel)
            hair_response = np.maximum(hair_response, bh.astype(np.float32))

        hair_mask = (hair_response > 24.0).astype(np.uint8)
        hair_mask = cv2.dilate(hair_mask, np.ones((2, 2), np.uint8), iterations=1)

        # Detect saturated specular highlights (if non-polarized leakage occurs)
        glare_mask = (np.min(image_bgr, axis=2) > 248).astype(np.uint8)

        excluded = np.clip(hair_mask + glare_mask, 0, 1)
        occlusion_ratio = float(np.mean(excluded))
        valid_skin_mask = (1 - excluded).astype(np.uint8)

        return valid_skin_mask, occlusion_ratio

    def normalize_illumination(
        self, image_bgr: np.ndarray, reference_roi: Optional[Tuple[int, int, int, int]] = None
    ) -> np.ndarray:
        """
        Applies deterministic white-balance gain normalization using an in-frame
        calibration patch (or brightest neutral percentile fallback).
        """
        img_float = image_bgr.astype(np.float32)
        if reference_roi is not None:
            x, y, w, h = reference_roi
            measured = np.mean(img_float[y : y + h, x : x + w], axis=(0, 1))
        else:
            # Gray-world / top-percentile neutral skin-border estimation
            measured = np.percentile(img_float.reshape(-1, 3), 95, axis=0)

        # Convert BGR measured to RGB order for gain calculation
        measured_rgb = measured[::-1] + 1e-6
        gain_rgb = self.white_ref / measured_rgb
        gain_bgr = gain_rgb[::-1]

        calibrated = np.clip(img_float * gain_bgr, 0, 255).astype(np.uint8)
        return calibrated

    def quantify_chromophores(
        self, cross_polarized_bgr: np.ndarray, valid_mask: np.ndarray
    ) -> Dict[str, np.ndarray | float]:
        """
        Beer-Lambert Optical Density decomposition on hair-free cross-polarized pixels.
        Separates Erythema (Hemoglobin) from Melanin (Pigmentation).
        """
        rgb = cv2.cvtColor(cross_polarized_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        linear_rgb = np.power(np.clip(rgb, 1e-4, 1.0), 2.2)

        R, G = linear_rgb[:, :, 0], linear_rgb[:, :, 1]
        od_red = -np.log10(R)
        od_green = -np.log10(G)

        erythema_map = np.clip(od_green - od_red, 0.0, None)
        melanin_map = np.clip(od_red, 0.0, None)

        clean_pixels = valid_mask == 1
        erythema_score = float(np.mean(erythema_map[clean_pixels])) if np.any(clean_pixels) else 0.0
        melanin_score = float(np.mean(melanin_map[clean_pixels])) if np.any(clean_pixels) else 0.0

        return {
            "erythema_score": round(erythema_score, 4),
            "melanin_score": round(melanin_score, 4),
            "erythema_map": erythema_map,
            "melanin_map": melanin_map,
        }

    def quantify_uv_fluorescence(
        self,
        uv_365nm_bgr: np.ndarray,
        valid_mask: np.ndarray,
        dark_frame_bgr: Optional[np.ndarray] = None,
    ) -> Dict[str, float | int]:
        """
        Isolates Porphyrin (red-orange) and Sebum (blue-green) fluorescence foci
        under 365nm Long-Wave UV with optional dark-frame ambient subtraction.
        """
        uv = uv_365nm_bgr.astype(np.float32)
        if dark_frame_bgr is not None:
            uv = np.clip(uv - dark_frame_bgr.astype(np.float32), 0, 255)

        porphyrin_channel = uv[:, :, 2] * valid_mask
        sebum_channel = (0.5 * uv[:, :, 0] + 0.5 * uv[:, :, 1]) * valid_mask

        # Adaptive foci segmentation (top 3% fluorescence peaks above noise floor)
        active_vals = porphyrin_channel[valid_mask == 1]
        thresh = max(float(np.percentile(active_vals, 97)), 35.0) if active_vals.size > 0 else 255.0
        foci_binary = (porphyrin_channel > thresh).astype(np.uint8)
        num_labels, _ = cv2.connectedComponents(foci_binary)

        clean_sebum = sebum_channel[valid_mask == 1]
        sebum_mean = float(np.mean(clean_sebum)) if clean_sebum.size > 0 else 0.0

        return {
            "porphyrin_foci_count": max(0, int(num_labels - 1)),
            "sebum_fluorescence_mean": round(sebum_mean, 2),
        }

    def run_full_scan(
        self,
        cross_polarized_bgr: np.ndarray,
        uv_365nm_bgr: Optional[np.ndarray] = None,
        dark_frame_bgr: Optional[np.ndarray] = None,
    ) -> DermCalibrationReport:
        """Executes quality gating, hair masking, and multispectral quantification."""
        valid_mask, occlusion = self.extract_hair_and_glare_mask(cross_polarized_bgr)

        if occlusion > self.max_hair_occlusion:
            return DermCalibrationReport(
                is_valid=False,
                rejection_reason=f"High hair/glare occlusion ({occlusion*100:.1f}% > {self.max_hair_occlusion*100:.0f}%)",
                hair_occlusion_ratio=round(occlusion, 4),
                erythema_index=0.0,
                melanin_index=0.0,
                porphyrin_foci_count=0,
                sebum_fluorescence_mean=0.0,
                confidence_score=0.0,
            )

        norm_cross = self.normalize_illumination(cross_polarized_bgr)
        chromo = self.quantify_chromophores(norm_cross, valid_mask)

        porphyrin_count = 0
        sebum_mean = 0.0
        if uv_365nm_bgr is not None:
            uv_res = self.quantify_uv_fluorescence(uv_365nm_bgr, valid_mask, dark_frame_bgr)
            porphyrin_count = int(uv_res["porphyrin_foci_count"])
            sebum_mean = float(uv_res["sebum_fluorescence_mean"])

        confidence = round(max(0.0, 1.0 - (occlusion * 1.5)), 3)

        return DermCalibrationReport(
            is_valid=True,
            rejection_reason=None,
            hair_occlusion_ratio=round(occlusion, 4),
            erythema_index=float(chromo["erythema_score"]),
            melanin_index=float(chromo["melanin_score"]),
            porphyrin_foci_count=porphyrin_count,
            sebum_fluorescence_mean=sebum_mean,
            confidence_score=confidence,
        )


if __name__ == "__main__":
    # Self-test simulating a nevus/lesion with overlapping hairs + 365nm UV scan
    skin = np.full((256, 256, 3), (170, 195, 235), dtype=np.uint8)
    cv2.circle(skin, (128, 128), 55, (95, 115, 165), -1)  # Pigmented nevus
    # Draw simulated hairs across the lesion
    cv2.line(skin, (60, 40), (190, 210), (35, 30, 28), 2)
    cv2.line(skin, (90, 220), (175, 50), (40, 35, 30), 2)

    # Simulated 365nm UV frame with porphyrin foci
    uv_sim = np.full((256, 256, 3), (110, 45, 20), dtype=np.uint8)
    for pt in [(110, 115), (140, 130), (125, 150)]:
        cv2.circle(uv_sim, pt, 3, (30, 80, 240), -1)

    pipeline = OptoCalibDermPipeline()
    report = pipeline.run_full_scan(cross_polarized_bgr=skin, uv_365nm_bgr=uv_sim)
    print("Calibration Report:", report)
