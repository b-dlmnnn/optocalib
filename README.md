# OptoCalib-Lab

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![C++](https://img.shields.io/badge/C%2B%2B-C%2B%2B17-00599C.svg)]()
[![Python](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11-blue.svg)]()
[![Version](https://img.shields.io/badge/version-v0.8.0-green.svg)]()
[![napari](https://img.shields.io/badge/napari-plugin-purple.svg)]()


**Deterministic, physics-based optical calibration, specular glare decomposition & radiometric recovery engine for C++17 and napari.**

OptoCalib-Lab is a hardware- and domain-agnostic optical processing engine designed for **any vision system operating under challenging illumination, low-signal, or reflective surface conditions**. It separates true physical signals from sensor read-noise, decomposes specular glare, and enforces `CIEDE2000` perceptual color accuracy in real time—without black-box AI hallucinations.

![OptoCalib-Lab Demo](assets/optocalib_demo.gif)
*(System Demonstration — `1mLux` Low-Light Mode: Real-time temporal denoising and radiometric signal recovery on an uncalibrated multi-frame sensor stack.)*

---

## 🌐 Cross-Industry Applicability

Because light scattering, polarization, and sensor photon noise are governed by universal physical laws, OptoCalib-Lab serves as a foundational calibration layer across all optical imaging sectors:

| Industry / Sector | Core Optical Challenge | OptoCalib-Lab Engine Capability |
| :--- | :--- | :--- |
| **🏭 Industrial & Manufacturing** | Specular glare on metallic, glass, and coated surfaces | **Specular Glare Decomposition** for true surface geometry & sub-100µm inspection |
| **🔬 Semiconductor & Electronics AOI** | High-contrast solder joints and reflective wafers | **Radiometric & Polarization Modeling** for deterministic defect detection |
| **🤖 Robotics & Autonomous Systems** | Extreme low-light (`1mLux`), harsh shadows, and sensor glare | **Temporal Multi-Frame Denoising** for zero-hallucination perception |
| **🛰️ Aerospace, Defense & Remote Sensing** | Atmospheric scattering, long-range haze, and wide dynamic range | **16-bit Linear Radiometric Recovery** & noise-floor suppression |
| **🧬 Medical, Clinical & Life Sciences** | Tissue/surface specular reflections, weak signals, and color drift | **Modular Domain Pipelines** (`extensions/derm_calibration_pipeline.py`) with `CIEDE2000` fidelity |
| **🚜 AgriTech & Environmental Vision** | Variable outdoor lighting and glossy/wet surface reflections | **Illuminant-Invariant Normalization** (`CIE XYZ / sRGB D65`) |

---

## 📂 Repository Architecture

```text
optocalib/
├── optocalib/                       # Domain-agnostic core physics & C++17 engine
│   ├── accelerate.py                # Zero-overhead C++17 edge kernel exporter
│   ├── colorimetry.py               # CIE XYZ, sRGB (D65) & CIEDE2000 calibration
│   ├── napari_plugin.py             # Interactive multi-dimensional GUI widget
│   └── profiles.py                  # Hardware-agnostic sensor & optical profiles
├── extensions/                      # Modular domain-specific reference pipelines
│   └── derm_calibration_pipeline.py # Reference pipeline for surface glare, occlusion & white-balance
├── benchmarks/                      # Latency & radiometric validation suite
└── assets/                          # System demo GIFs and status badges
```

---

## 🎯 Core Technical Capabilities

* **Specular Glare & Scattering Decomposition:** Isolates surface reflections and occlusions from underlying material or structural features using deterministic optical modeling.
* **Ultra-Low-Light Temporal Denoising:** Fuses multi-frame raw sensor stacks (`8-bit` to `16-bit Linear`) to suppress read-noise and dark current down to `1 mLux`.
* **Deterministic Color & Radiometric Calibration:** Maps raw linear sensor data to calibrated `CIE XYZ / sRGB (D65)` spaces using reference calibration targets or statistical illuminant normalization.
* **Zero-Overhead C++17 Edge Export:** Visually tune optical parameters (`pixel pitch`, `focal length`, `aperture`) inside `napari`, then export standalone C++17 kernels for embedded deployment (Jetson, x86, ARM).

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com
cd optocalib

# 2. Install package and napari plugin
pip install -e .

# 3. Launch the interactive calibration lab
napari -w optocalib
```

---

## 📊 Performance Benchmarks (1080p, 16-bit Linear)

| Pipeline Stage | Python Prototype | Exported C++17 Edge Kernel |
| :--- | :---: | :---: |
| **Specular Glare Decomposition** | 14.5 ms | **1.6 ms** |
| **Temporal Multi-Frame Denoise (6-frame)** | 18.4 ms | **2.1 ms** |
| **Radiometric & CIEDE2000 Calibration** | 9.2 ms | **0.8 ms** |
| **Total End-to-End Latency** | **42.1 ms** | **< 4.5 ms** |

---

## 📄 License
Distributed under the Apache-2.0 License. See `LICENSE` for more information.
