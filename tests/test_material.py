import numpy as np
from optocalib import (
    analyze_acoustic_tap,
    estimate_material_signature,
    fuse_audiovisual_material,
)


def test_dry_matte_vs_wet_dielectric_surface():
    rng = np.random.default_rng(7)
    # 1. Dry matte gray surface (uniform diffuse reflectance, no sharp glints)
    dry = np.clip(0.45 + rng.normal(0.0, 0.015, (96, 96, 3)), 0.0, 1.0).astype(np.float32)
    sig_dry = estimate_material_signature(dry)
    assert sig_dry.dominant_class == "DRY_MATTE"
    assert sig_dry.wetness_index < 0.30

    # 2. Wet dielectric surface: darkened diffuse base + uncolored white specular water glints
    wet = np.clip(0.16 + rng.normal(0.0, 0.01, (96, 96, 3)), 0.0, 1.0).astype(np.float32)
    wet[15:30, 20:50] = [0.96, 0.96, 0.96]
    wet[50:65, 45:75] = [0.95, 0.95, 0.95]
    sig_wet = estimate_material_signature(wet)
    assert sig_wet.wetness_index > sig_dry.wetness_index
    assert sig_wet.dominant_class == "WET_SURFACE"


def test_audiovisual_metallic_and_wood_resonance():
    sr = 44100
    t = np.linspace(0, 0.15, int(sr * 0.15), endpoint=False)

    # 1. Metallic surface (tinted specular reflection) + high-frequency ringing tap (3400 Hz)
    metal_tap = (np.sin(2 * np.pi * 3400 * t) * np.exp(-t * 18.0)).astype(np.float32)
    metal_img = np.full((64, 64, 3), [0.42, 0.34, 0.15], dtype=np.float32)
    metal_img[10:28, 10:54] = [0.98, 0.88, 0.62]  # Chromatic metallic specular reflection

    res_metal = fuse_audiovisual_material(metal_img, metal_tap, sample_rate=sr)
    assert res_metal.optical_class == "METALLIC_SPECULAR"
    assert res_metal.acoustic_class == "METALLIC_OR_GLASS"
    assert res_metal.fused_class == "METALLIC_RESONANT"
    assert res_metal.confidence >= 0.90

    # 2. Wood/Polymer tap (1200 Hz, fast damping)
    wood_tap = (np.sin(2 * np.pi * 1200 * t) * np.exp(-t * 65.0)).astype(np.float32)
    ac_wood, _, _ = analyze_acoustic_tap(wood_tap, sample_rate=sr)
    assert ac_wood == "WOOD_OR_POLYMER"
