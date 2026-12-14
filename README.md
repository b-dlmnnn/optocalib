# OptoCalib-Lab

[![PyPI](https://img.shields.io/badge/PyPI-optocalib--lab-blue)](https://pypi.org/project/optocalib-lab/) ![license](https://img.shields.io/badge/license-Apache--2.0-blue) ![C++](https://img.shields.io/badge/C%2B%2B-C%2B%2B17-00599C) ![python](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11-3776AB) ![version](https://img.shields.io/badge/version-v0.9.3-2ea44f)

**Physics-Based Optical Calibration, Photon-Starved Low-Light Recovery & Radiometric Colorimetry Library** for Python and C++17.

> **Disclaimer:** Research and engineering library for sensor radiometric calibration and low-light restoration. Synthetic photon-starved benchmarks use controlled Poisson-Gaussian noise models on real driving frames rather than certified automotive ISP hardware.

![OptoCalib-Lab Night Vision Demo](https://raw.githubusercontent.com/b-dlmnnn/optocalib/main/assets/optocalib_demo.gif)

*Split-screen evaluation on a **nuScenes night driving sequence**: Simulated photon-starved RAW sensor input (`<1 mLux`, left) vs. deterministic Anscombe variance-stabilized and chromaticity-preserving restoration (`recover_photon_starved_color`, right).*

---

## Measured Validation Benchmarks

Evaluated on **Apple Silicon (Python / NumPy)** across an **864 × 486** linear radiance frame degraded with simulated Poisson shot noise and Gaussian read noise (`sigma = 0.0020`, `12.0x` radiometric gain):

| Evaluation Metric | Photon-Starved Input | OptoCalib Restored | Net Improvement | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Signal Fidelity (PSNR vs. Reference)** | **18.53 dB** | **21.67 dB** | **+3.15 dB** | Linear radiance reconstruction |
| **Perceptual Color Error (Mean CIEDE2000 `ΔE00`)** | **10.82** | **10.04** | **-0.78 ΔE00** | Lower is closer to reference color |
| **Single-Frame Execution Latency (CPU)** | — | **67.5 ms** | **~15 FPS** | Pure vectorized NumPy (`864×486`) |

---

## Core Capabilities

* **Photon-Starved Low-Light Recovery (`low_light.py`):** Applies generalized Anscombe variance stabilization to separate Poisson shot noise and Gaussian read noise in linear RAW space, followed by chromaticity-preserving luminance recovery to prevent color washout in dark scenes.
* **Deterministic Colorimetry (`colorimetry.py`):** Maps linear sensor measurements to calibrated `CIE Lab / XYZ / sRGB (D65)` spaces using `3×3` Color Correction Matrices (CCM) audited via perceptual `CIEDE2000` (`ΔE00`) metrics.
* **Specular Glare & Polarization Decomposition (`polarization.py`, `scientific.py`):** Separates saturated surface reflections from underlying diffuse features and normalizes multi-illuminant drift.
* **C++17 Edge Kernel Export (`accelerate.py`, `edge_export.py`):** Exports calibrated radiometric parameters and optical kernels into standalone C++17 headers for low-latency embedded deployment.

---

## Quick Start

```bash
# Install from PyPI
pip install optocalib-lab

# Or install from source
git clone https://github.com/b-dlmnnn/optocalib.git
cd optocalib
pip install -e .
```

```python
import numpy as np
from optocalib import recover_photon_starved_color

# linear_raw: HxWx3 float32 linear sensor array in [0, 1]
restored = recover_photon_starved_color(
    linear_raw,
    read_noise_sigma=0.0020,
    exposure_boost=12.0,
    chroma_preserve=0.95,
)
```

---

## Dataset Attribution & License

* **Night Driving Visualization:** Demo frames use the [nuScenes v1.0-mini](https://nuscenes.org) dataset by Motional (CC BY-NC-SA 4.0), degraded with synthetic Poisson-Gaussian sensor noise to benchmark low-light recovery.
* **Code License:** Distributed under the Apache-2.0 License. See `LICENSE` for details.
