import numpy as np
from optocalib import recover_photon_starved_color

def test_recover_photon_starved_color_preserves_chromaticity():
    rng = np.random.default_rng(42)
    # Simulate <1 mLux dark red/blue patches with Poisson shot + Gaussian read noise
    clean = np.zeros((32, 32, 3), dtype=np.float32)
    clean[:, :16, 0] = 0.015  # dim red
    clean[:, 16:, 2] = 0.015  # dim blue
    noisy = np.clip(clean + rng.normal(0, 0.002, clean.shape).astype(np.float32), 0.0, 1.0)
    out = recover_photon_starved_color(noisy, read_noise_sigma=0.002, exposure_boost=12.0)
    assert out.shape == clean.shape
    assert np.mean(out[:, :16, 0]) > np.mean(out[:, :16, 1]) * 1.5
    assert np.mean(out[:, 16:, 2]) > np.mean(out[:, 16:, 1]) * 1.5
