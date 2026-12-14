# OptoCalib-Lab

![license](https://img.shields.io/badge/license-Apache--2.0-blue) ![C++](https://img.shields.io/badge/C%2B%2B-C%2B%2B17-00599C) ![python](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11-3776AB) ![version](https://img.shields.io/badge/version-v0.9.2-2ea44f) ![napari](https://img.shields.io/badge/napari-plugin-8a2be2)


**Deterministic, physics-based optical calibration & radiometric recovery engine for C++17 and napari.**

Decomposes specular glare, calibrates `CIEDE2000` color accuracy, and fuses multi-frame ultra-low-light (`1mLux`) sensor stacks in real time.

![OptoCalib-Lab Demo](https://raw.githubusercontent.com/b-dlmnnn/optocalib/main/assets/optocalib_demo.gif)

---

## Core Capabilities

* **Specular Glare & Illumination Calibration:** Separates saturated surface reflections from underlying features and normalizes illuminant drift using deterministic white-balance and radiometric modeling.
* **Ultra-Low-Light Temporal Denoising:** Fuses multi-frame raw sensor stacks (`8-bit` to `16-bit Linear`) to suppress read-noise and photon shot noise without AI hallucination.
* **Deterministic Colorimetry (`CIEDE2000`):** Maps raw linear sensor data to calibrated `CIE XYZ / sRGB (D65)` spaces with verifiable perceptual color accuracy.
* **C++17 Edge Kernel Export:** Tune optical parameters (`pixel pitch`, `focal length`, `aperture`) interactively in `napari`, then export standalone C++17 processing kernels for low-latency deployment.

---

## Repository Structure

* `optocalib/` — Domain-agnostic core physics, colorimetry (`colorimetry.py`), `napari` GUI plugin (`napari_plugin.py`), and C++17 export engine (`accelerate.py`).
* `extensions/` — Modular domain-specific calibration pipelines built on top of the core engine (e.g., `derm_calibration_pipeline.py` for surface glare masking and white-balance normalization).
* `benchmarks/` — Latency and radiometric validation scripts.

---

## Quick Start

```bash
git clone https://github.com/b-dlmnnn/optocalib.git/b-dlmnnn/optocalib.git
cd optocalib
pip install -e .
napari -w optocalib
```

---

## License

Distributed under the Apache-2.0 License. See `LICENSE` for more information.
