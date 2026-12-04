from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np


@dataclass
class BandFidelityReport:
    group_name: str
    sample_count: int
    mean_de00: float
    median_de00: float
    p95_de00: float
    max_de00: float
    pass_threshold: bool


def ciede2000_batch(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Vectorized CIEDE2000 color difference for Nx3 CIE Lab arrays."""
    L1, a1, b1 = lab1[:, 0], lab1[:, 1], lab1[:, 2]
    L2, a2, b2 = lab2[:, 0], lab2[:, 1], lab2[:, 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)

    G = 0.5 * (1.0 - np.sqrt((C_bar**7) / (C_bar**7 + 25.0**7)))
    a1_p = (1.0 + G) * a1
    a2_p = (1.0 + G) * a2

    C1_p = np.hypot(a1_p, b1)
    C2_p = np.hypot(a2_p, b2)

    h1_p = np.degrees(np.arctan2(b1, a1_p)) % 360.0
    h2_p = np.degrees(np.arctan2(b2, a2_p)) % 360.0

    dL_p = L2 - L1
    dC_p = C2_p - C1_p

    dh_p = h2_p - h1_p
    dh_p = np.where((C1_p * C2_p) == 0, 0.0, dh_p)
    dh_p = np.where(dh_p > 180.0, dh_p - 360.0, dh_p)
    dh_p = np.where(dh_p < -180.0, dh_p + 360.0, dh_p)

    dH_p = 2.0 * np.sqrt(C1_p * C2_p) * np.sin(np.radians(dh_p * 0.5))

    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (C1_p + C2_p)

    h_sum = h1_p + h2_p
    h_bar_p = np.where(
        (C1_p * C2_p) == 0,
        h_sum,
        np.where(
            np.abs(h1_p - h2_p) <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )

    d_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    R_C = 2.0 * np.sqrt((C_bar_p**7) / (C_bar_p**7 + 25.0**7))

    S_L = 1.0 + (0.015 * ((L_bar_p - 50.0) ** 2)) / np.sqrt(20.0 + ((L_bar_p - 50.0) ** 2))
    S_C = 1.0 + 0.045 * C_bar_p
    S_H = 1.0 + 0.015 * C_bar_p * T
    R_T = -np.sin(np.radians(2.0 * d_theta)) * R_C

    de00 = np.sqrt(
        (dL_p / S_L) ** 2
        + (dC_p / S_C) ** 2
        + (dH_p / S_H) ** 2
        + R_T * (dC_p / S_C) * (dH_p / S_H)
    )
    return de00


def audit_spectral_fidelity(
    measured_lab: np.ndarray,
    reference_lab: np.ndarray,
    group_labels: Optional[List[str]] = None,
    tolerance_de00: float = 2.0,
) -> Dict[str, BandFidelityReport]:
    """
    Evaluates color accuracy across stratified material, tonal, or spectral bands
    instead of relying on a single misleading global average.
    """
    m_lab = np.asarray(measured_lab, dtype=np.float64).reshape(-1, 3)
    r_lab = np.asarray(reference_lab, dtype=np.float64).reshape(-1, 3)

    if m_lab.shape != r_lab.shape:
        raise ValueError("measured_lab and reference_lab must have identical shape (N, 3).")

    errors = ciede2000_batch(m_lab, r_lab)
    labels = group_labels if group_labels is not None else ["global"] * len(errors)

    if len(labels) != len(errors):
        raise ValueError("group_labels length must match number of samples.")

    reports: Dict[str, BandFidelityReport] = {}
    unique_groups = sorted(set(labels))

    for grp in unique_groups:
        idx = [i for i, lbl in enumerate(labels) if lbl == grp]
        grp_err = errors[idx]
        p95 = float(np.percentile(grp_err, 95))
        reports[grp] = BandFidelityReport(
            group_name=grp,
            sample_count=len(grp_err),
            mean_de00=float(np.mean(grp_err)),
            median_de00=float(np.median(grp_err)),
            p95_de00=p95,
            max_de00=float(np.max(grp_err)),
            pass_threshold=bool(p95 <= tolerance_de00),
        )

    return reports
