from __future__ import annotations
import numpy as np
from magicgui import magic_factory
from optocalib.low_light import temporal_photon_fusion

@magic_factory(
    call_button="Run OptoCalib Radiometric Pipeline",
    pipeline_mode={"choices": ["1 mLux Temporal Night-Vision", "Polarization Glare Removal", "3x3 CCM Spectral Calibration"], "label": "Calibration Mode"},
    color_space={"choices": ["CIE XYZ / sRGB (D65)", "CIELAB Perceptual", "Linear 16-bit RAW"], "label": "Target Color Space"},
    sensor_bit_depth={"choices": ["16-bit Linear", "14-bit RAW", "12-bit CMOS"], "label": "Sensor Bit Depth"},
    illumination_mlux={"widget_type": "FloatSpinBox", "min": 0.1, "max": 1000.0, "step": 0.5, "label": "Illumination (mLux)"},
    pixel_pitch_um={"widget_type": "FloatSpinBox", "min": 1.0, "max": 12.0, "step": 0.1, "label": "Pixel Pitch (μm)"},
    focal_length_mm={"widget_type": "FloatSpinBox", "min": 4.0, "max": 200.0, "step": 1.0, "label": "Focal Length (mm)"},
    aperture_f={"widget_type": "FloatSpinBox", "min": 0.95, "max": 16.0, "step": 0.1, "label": "Lens Aperture (f/#)"},
    denoise_strength={"widget_type": "FloatSlider", "min": 0.0, "max": 12.0, "step": 0.5, "label": "Temporal Denoise"},
    micro_contrast={"widget_type": "FloatSlider", "min": 1.0, "max": 3.5, "step": 0.1, "label": "CLAHE Contrast"},
    black_level_pct={"widget_type": "FloatSlider", "min": 0.0, "max": 8.0, "step": 0.5, "label": "Black Floor (%)"},
    chroma_boost={"widget_type": "FloatSlider", "min": 0.8, "max": 1.6, "step": 0.05, "label": "Chroma Gain"},
    export_cpp17={"widget_type": "CheckBox", "label": "Export C++17 Edge Kernel"},
)
def optocalib_widget(
    image_stack: "napari.types.ImageData",
    pipeline_mode: str = "1 mLux Temporal Night-Vision",
    color_space: str = "CIE XYZ / sRGB (D65)",
    sensor_bit_depth: str = "16-bit Linear",
    illumination_mlux: float = 1.0,
    pixel_pitch_um: float = 3.45,
    focal_length_mm: float = 25.0,
    aperture_f: float = 1.4,
    denoise_strength: float = 6.5,
    micro_contrast: float = 1.4,
    black_level_pct: float = 2.0,
    chroma_boost: float = 1.15,
    export_cpp17: bool = True,
) -> "napari.types.ImageData":
    frames = [image_stack[i] for i in range(image_stack.shape[0])] if image_stack.ndim == 4 else [image_stack]
    return temporal_photon_fusion(
        frames,
        denoise_h=denoise_strength,
        micro_contrast=micro_contrast,
        black_level_pct=black_level_pct,
        chroma_boost=chroma_boost,
    )
