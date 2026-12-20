# OptoCalib-Lab








**Physics-Based Optical Calibration, Photon-Starved Low-Light Recovery & Radiometric Colorimetry Library** for Python and C++17.


> **Disclaimer:** Research and engineering library for sensor radiometric calibration and low-light restoration. Synthetic photon-starved benchmarks use controlled Poisson-Gaussian noise models applied to Public Domain imagery (NASA Archive via `scikit-image`) rather than certified raw automotive ISP hardware. Benchmarks apply an inverse-sRGB linearization approximation (IEC 61966-2-1 / Brooks et al., CVPR 2019) prior to Poisson-Gaussian noise injection.

![OptoCalib Live Napari Demo](assets/optocalib_demo.gif)
*Figure 1: Live interactive napari plugin demo showing deterministic radiometric recovery (`1 mLux Temporal Night-Vision`, `16-bit Linear`, `8-frame` uncalibrated sensor stack) with real-time optical parameter controls and C++17 edge kernel export.*

---

## Measured Validation Benchmarks

Evaluated on **Apple Silicon (Python / NumPy + Numba)** across an **`864 × 486`** linear radiance frame degraded with simulated Poisson shot noise and Gaussian read noise (`sigma = 0.0020`, `40x` extreme low-light radiometric gain; reproducible via `python examples/make_demo_figure.py`):

| Method | Signal Fidelity (PSNR) | Color Error (Mean CIEDE2000 `ΔE00`) | Median Latency (CPU) | Notes |

| :--- | :--- | :--- | :--- | :--- |
| **Naive Gain (`40x` Linear)** | `15.72 dB` | `21.84` | `< 1 ms` | Amplifies shot & read noise unchecked |
| **OptoCalib Single-Frame (`low_light.py`)** | **`22.61 dB`** (`+6.89 dB`) | **`9.04`** (`-12.80`) | **`85.4 ms`** | Single-shot VST + LAB chroma cleanup; C++17 exportable |
| **OptoCalib 8-Frame Burst (`burst_low_light_fusion`)** | **`24.16 dB`** (`+8.44 dB`) | **`6.15`** (`-15.69`) | `~119.6 ms` | Sub-pixel phase-aligned photon fusion for UAV/night vision |
| **OptoCalib 8-Frame Burst (`burst_low_light_fusion`)** | **`24.16 dB`** (`+8.44 dB`) | **`6.15`** (`-15.69`) | `~119.6 ms` | Sub-pixel phase-aligned photon fusion for UAV/night vision |

---


> **Full Multi-Image Validation & Ablation Audit:** See [`EVIDENCE.md`](EVIDENCE.md) for 100-image 95% confidence interval curves across `4x / 12x / 32x` gain regimes, dark-vs-bright `ΔE00` error decomposition, and `N=50` latency percentiles.

## Core Capabilities

* **Photon-Starved Low-Light Recovery (`low_light.py`):** Applies generalized Anscombe variance stabilization to separate Poisson shot noise and Gaussian read noise in linear RAW space, followed by chromaticity-preserving luminance recovery to prevent color washout in dark scenes.
* **Deterministic Colorimetry (`colorimetry.py`):** Maps linear sensor measurements to calibrated `CIE Lab / XYZ / sRGB (D65)` spaces using `3×3` Color Correction Matrices (CCM) audited via perceptual `CIEDE2000` (`ΔE00`) metrics.
* **Specular Glare & Polarization Decomposition (`polarization.py`, `scientific.py`):** Separates saturated surface reflections from underlying diffuse features and normalizes multi-illuminant drift.
* **C++17 Edge Kernel Export (`accelerate.py`, `edge_export.py`):** Exports calibrated radiometric parameters and optical kernels into standalone C++17 headers for low-latency embedded deployment.
- **Experimental Surface Wetness & Acoustic Resonance (`optocalib/experimental/material.py` — Unvalidated):** Exploratory Fresnel specular ratio and FFT acoustic tap fusion prototype kept separate from validated core calibration.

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

# linear_raw: HxWx3 float32 linear sensor array in [0, 1]
    linear_raw,
    read_noise_sigma=0.0020,
    exposure_boost=12.0,
    chroma_preserve=0.95,
)
```

---

## License

* **Code License:** Distributed under the Apache-2.0 License. See `LICENSE` for details.
