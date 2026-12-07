# OptoCalib-Lab

![license](https://img.shields.io/badge/license-Apache--2.0-blue) ![C++](https://img.shields.io/badge/C%2B%2B-C%2B%2B17-00599C) ![python](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11-3776AB) ![version](https://img.shields.io/badge/version-v0.8.0-2ea44f) ![napari](https://img.shields.io/badge/napari-plugin-8a2be2)


Deterministic, physics-based optical calibration & radiometric recovery engine for C++17 and napari.

Decomposes specular glare, calibrates CIEDE2000 color accuracy, and fuses multi-frame ultra-low-light sensor stacks in real time.











![OptoCalib Scientific Viewer Demo](assets/optocalib_demo.gif)

*Demo preview: Simulated low-light photon shot noise & temporal fusion pipeline rendered in Napari using reference microscopy data (`skimage.data.cells3d`, BSD-3-Clause).*


Physics-Based Optical Calibration, Polarization Glare Decomposition, and Perceptual Colorimetry Engine (`v0.8.0`).







### Simulated Multi-Condition Colorimetry Benchmark (24-Patch ColorChecker, Leave-One-Patch-Out)

| Metric | Uncalibrated Raw | OptoCalib (3x3 CCM) | Improvement |
| :--- | :---: | :---: | :---: |
| **Mean ΔE** | 26.59 | **4.60** | **-82.7%** |
| **Median ΔE** | 23.55 | **3.67** | **-84.4%** |
| **P95 ΔE** | 56.99 | **10.91** | **-80.9%** |
| **Core Solve Time** | - | **0.012 ms** | Real-Time Ready |

### Core Engineering Modules
* **Hardware-Specific Sensor & Illuminant Profiling (`optocalib.profiles`):** Save and load hardware-specific `3x3` Color Correction Matrices (CCM), white-balance gains, time-series sensor drift logs, and deterministic test vectors that other implementations can verify against.
* **Polarization Glare & Subsurface Decomposition (`optocalib.polarization`):** Mathematically separates parallel- and cross-polarized captures into pure surface specular reflection and subsurface diffuse radiance.
* **Stratified Spectral Fidelity Auditor (`optocalib.spectral_fidelity`):** Evaluates vectorized `CIEDE2000 (ΔE00)` distributions (Mean, Median, P95, and Max) across stratified material, spectral, or tonal bands rather than relying on a single global average.
* **Decoupled Color-Only Pipeline (`optocalib.pipeline`):** Apply radiometric white-balance and CCM calibration independently of geometric ArUco/homography warping for markerless or pre-aligned imaging workflows.
* **Perceptual Colorimetry (CIEDE2000) & Numba Acceleration:** Verified `CIEDE2000` engine, 16-bit linear RAW pipeline, sub-pixel ArUco corner refinement, and fused Numba JIT kernels (`~0.57 ms` core compute latency; `~105 ms` end-to-end on bench hardware) with automatic NumPy fallback.

### Development & Local Execution

```bash
git clone https://github.com
cd optocalib
pip install -r requirements-demo.txt
python3 benchmarks/validate_open_datasets.py
```

---

### Embedded C++17 & AI Pipeline Benchmarks (`1920×1080` Full HD)

| Execution Target | Operation | Footprint / Output | Latency (1080p) | Throughput |
| :--- | :--- | :--- | :--- | :--- |
| **Portable C++17 Kernel (`edge_export`)** | WB + `3×3` CCM Pixel Kernel | **48 Bytes** static ROM (`35.7 KB` binary) | **0.85 ms** | **1,176 FPS** |
| **NN Preprocessing Bridge (`ai_bridge`)** | Fused WB + `3×3` CCM + `HWC→NCHW` Norm | Contiguous `(1, 3, 1080, 1920)` `float32` | **< 2.5 ms** | **400+ FPS** |
| **Multi-Frame Photon Fusion (`low_light`)** | Temporal Photon Fusion + LIME + Denoise | Calibrated `sRGB` / `16-bit` | **Real-Time** | **Edge Ready** |

---

### Multi-Frame Low-Light Photon Fusion (`optocalib.low_light`)

Multi-frame temporal photon fusion, LIME illumination recovery, and `3×3` CCM spectral calibration (`1 mLux` simulated dark sensor recovery):


