# OptoCalib-Lab








**Physics-Based Optical Calibration, Photon-Starved Low-Light Recovery & Radiometric Colorimetry Library** for Python and C++17.



![OptoCalib Live Napari Demo](assets/optocalib_demo.gif)
*Figure 1: Deterministic radiometric recovery and noise-aware low-light restoration running in napari (16-bit linear input, 8-frame burst, CPU median latency 119.6 ms).*


---

## Measured Validation Benchmarks

Evaluated on **Apple Silicon (Python / NumPy + Numba)** across an **`864 × 486`** linear radiance frame degraded with simulated Poisson shot noise and Gaussian read noise (`sigma = 0.0020`, `40x` extreme low-light radiometric gain; reproducible via `python examples/make_demo_figure.py`):


| Method | PSNR (dB) | Mean ΔE00 | Median Latency (CPU) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Naive gain (40×, linear) | 15.72 | 21.84 | < 1 ms | Amplifies shot and read noise |
| OptoCalib single-frame | 22.61 (+6.89) | 9.04 (-12.80) | 85.4 ms | Anscombe + LAB chroma denoising |
| OptoCalib 8-frame burst | 24.16 (+8.44) | 6.15 (-15.69) | 119.6 ms | Multi-frame temporal burst fusion |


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
