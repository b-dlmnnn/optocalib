import numpy as np
import pytest

from optocalib.profiles import SensorProfile
from optocalib.polarization import decompose_polarization
from optocalib.spectral_fidelity import ciede2000_batch, audit_spectral_fidelity
from optocalib.pipeline import apply_color_only


def test_sensor_profile_save_load_and_drift(tmp_path):
    profile = SensorProfile(
        profile_id="imx477_led5000k",
        sensor_model="Sony IMX477",
        illuminant_kelvin=5000,
        ccm=[[1.1, -0.05, -0.05], [-0.05, 1.05, 0.0], [0.0, -0.1, 1.1]],
        wb_gains=[1.2, 1.0, 1.3],
        metadata={"facility": "Lab-A", "lens": "16mm"},
    )
    profile.log_drift(mean_de00=0.85, p95_de00=1.42, notes="Initial baseline")

    saved_file = profile.save(tmp_path / "sensor_profile.json")
    loaded = SensorProfile.load(saved_file)

    assert loaded.profile_id == "imx477_led5000k"
    assert loaded.illuminant_kelvin == 5000
    assert len(loaded.drift_history) == 1
    assert np.isclose(loaded.drift_history[0].p95_de00, 1.42)

    vectors = loaded.export_portable_vectors(np.array([[0.5, 0.5, 0.5]]))
    assert len(vectors["ccm_row_major"]) == 9
    assert len(vectors["test_expected_linear_rgb"][0]) == 3


def test_polarization_decomposition_separates_glare():
    # Simulated 4x4 RGB scene: diffuse base = 0.4, localized specular glare = 0.5
    cross_img = np.full((4, 4, 3), 0.4, dtype=np.float32)
    parallel_img = cross_img.copy()
    parallel_img[1:3, 1:3, :] += 0.5  # Glare hotspot in the center

    res = decompose_polarization(parallel_img, cross_img)

    # Center pixels should isolate the 0.5 specular reflection
    assert np.allclose(res.specular_surface[1:3, 1:3, :], 0.5, atol=1e-5)
    # Outer pixels have zero glare
    assert np.allclose(res.specular_surface[0, 0, :], 0.0, atol=1e-5)
    # Diffuse component preserves subsurface base without glare
    assert np.allclose(res.diffuse_subsurface, 0.4, atol=1e-5)
    assert 0.0 < res.mean_glare_fraction < 1.0


def test_spectral_fidelity_stratified_audit():
    ref_lab = np.array([
        [50.0, 10.0, 15.0],
        [60.0, 12.0, 18.0],
        [30.0, 5.0, 8.0],
        [32.0, 6.0, 9.0],
    ])
    # Group A has tiny error (~0.5 dE00), Group B has large drift (~4.5 dE00)
    meas_lab = np.array([
        [50.4, 10.2, 15.1],
        [60.3, 11.8, 18.2],
        [34.5, 7.0, 10.0],
        [36.5, 8.0, 11.0],
    ])
    labels = ["band_light", "band_light", "band_dark", "band_dark"]

    reports = audit_spectral_fidelity(meas_lab, ref_lab, group_labels=labels, tolerance_de00=2.0)

    assert reports["band_light"].pass_threshold is True
    assert reports["band_dark"].pass_threshold is False
    assert reports["band_dark"].p95_de00 > reports["band_light"].p95_de00


def test_color_only_pipeline_preserves_geometry():
    # Identity profile should return exact same uint8 image without geometric warping
    identity_profile = SensorProfile(
        profile_id="identity",
        sensor_model="Ideal",
        illuminant_kelvin=6500,
        ccm=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        wb_gains=[1.0, 1.0, 1.0],
        gamma=2.2,
    )
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)

    out = apply_color_only(img, identity_profile)

    assert out.shape == img.shape
    assert out.dtype == np.uint8
    assert np.allclose(out, img, atol=1)
