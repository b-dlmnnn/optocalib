import numpy as np
from optocalib.scientific import (
    fit_color_correction_matrix,
    apply_color_correction_matrix,
    detect_specular_glare_mask,
    refine_corners_subpixel,
)


def test_ccm_recovers_linear_transform():
    rng = np.random.default_rng(7)
    ref = rng.uniform(0.1, 0.9, size=(24, 3)).astype(np.float32)
    true_mix = np.array([[1.2, -0.1, 0.05], [0.05, 0.9, 0.1], [-0.05, 0.08, 1.15]], dtype=np.float32)
    measured = np.clip(ref @ np.linalg.inv(true_mix), 0.0, 1.0)
    ccm = fit_color_correction_matrix(measured, ref, ridge_lambda=1e-7)
    recovered = apply_color_correction_matrix(measured, ccm)
    assert np.mean(np.abs(recovered - ref)) < 2e-3


def test_specular_glare_mask():
    img = np.full((64, 64, 3), (80, 120, 160), dtype=np.uint8)
    img[10:20, 10:20] = (255, 255, 255)
    mask = detect_specular_glare_mask(img)
    assert mask[15, 15]
    assert not mask[0, 0]


def test_subpixel_refinement_shape():
    gray = np.zeros((100, 100), dtype=np.uint8)
    gray[20:80, 20:80] = 255
    corners = np.array([[20.4, 20.3], [79.6, 20.2]], dtype=np.float32)
    refined = refine_corners_subpixel(gray, corners)
    assert refined.shape == corners.shape
