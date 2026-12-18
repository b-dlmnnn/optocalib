import json
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
from optocalib.low_light import recover_photon_starved_color
from optocalib.colorimetry import linear_to_srgb, bgr_to_lab, delta_e00

def load_real_linear_scene(path: str, target_w: int = 864, target_h: int = 486) -> np.ndarray:
    """Load a CC0 real-world photograph and apply inverse-sRGB (Brooks et al., CVPR 2019) to linear radiance."""
    bgr = cv2.imread(path)
    if bgr is None:
        raise FileNotFoundError(f"Could not load image at {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
    # Exact IEC 61966-2-1 inverse-sRGB linearization
    linear = np.where(rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4))
    return np.clip(linear.astype(np.float32), 0.0, 1.0)

def simulate_poisson_gauss(ref_lin: np.ndarray, sigma: float = 0.0020, gain: float = 12.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    starved = ref_lin / gain
    peak = 1200.0
    shot = rng.poisson(np.clip(starved, 0.0, 1.0) * peak).astype(np.float32) / peak
    read = rng.normal(0.0, sigma, size=ref_lin.shape).astype(np.float32)
    return np.clip(shot + read, 0.0, 1.0)

def compute_metrics(ref_lin: np.ndarray, est_lin: np.ndarray) -> tuple[float, float, np.ndarray]:
    ref_srgb = np.clip(linear_to_srgb(ref_lin), 0.0, 1.0)
    est_srgb = np.clip(linear_to_srgb(est_lin), 0.0, 1.0)
    mse = float(np.mean((ref_srgb - est_srgb) ** 2))
    psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-12)))

    ref_bgr = (ref_srgb[:, :, ::-1] * 255.0).astype(np.uint8)
    est_bgr = (est_srgb[:, :, ::-1] * 255.0).astype(np.uint8)
    ref_lab = bgr_to_lab(ref_bgr)
    est_lab = bgr_to_lab(est_bgr)
    h, w, _ = ref_lab.shape
    de_flat = np.array([delta_e00(p1, p2) for p1, p2 in zip(ref_lab.reshape(-1, 3), est_lab.reshape(-1, 3))], dtype=np.float32)
    de_map = de_flat.reshape(h, w)
    return psnr, float(np.mean(de_map)), de_map

def main() -> None:
    gain = 12.0
    sigma = 0.0020
    ref = load_real_linear_scene("assets/cc0_scene.png", 864, 486)
    noisy = simulate_poisson_gauss(ref, sigma=sigma, gain=gain, seed=0)

    # 1. Naive Gain Baseline
    naive = np.clip(noisy * gain, 0.0, 1.0)

    # 2. Anscombe VST + NLM Baseline
    anscombe = 2.0 * np.sqrt(np.maximum(naive + 3.0 / 8.0, 0.0))
    anscombe_u8 = np.clip((anscombe / np.max(anscombe)) * 255.0, 0, 255).astype(np.uint8)
    denoised_u8 = cv2.fastNlMeansDenoisingColored(anscombe_u8, None, 10, 10, 7, 21)
    anscombe_den = (denoised_u8.astype(np.float32) / 255.0) * np.max(anscombe)
    vst_baseline = np.clip((anscombe_den / 2.0) ** 2 - 3.0 / 8.0, 0.0, 1.0)

    # 3. OptoCalib Physics-Based Radiometric Recovery (1 warm-up + 10-run median latency)
    _ = recover_photon_starved_color(noisy, gain=gain, read_noise_sigma=sigma)
    times = []
    for _ in range(10):
        t0 = time.perf_counter()
        restored = np.clip(recover_photon_starved_color(noisy, gain=gain, read_noise_sigma=sigma), 0.0, 1.0)
        times.append((time.perf_counter() - t0) * 1000.0)
    latency_ms = float(np.median(times))

    psnr_naive, de_naive, _ = compute_metrics(ref, naive)
    psnr_vst, de_vst, _ = compute_metrics(ref, vst_baseline)
    psnr_opt, de_opt, de_map = compute_metrics(ref, restored)

    metrics = {
        "source_image": "NASA Public Domain Archive (rocket, scikit-image)",
        "resolution": "864x486",
        "noise_sigma": sigma,
        "radiometric_gain": gain,
        "seed": 0,
        "naive_gain": {"psnr_db": round(psnr_naive, 2), "mean_delta_e00": round(de_naive, 2)},
        "anscombe_nlm_baseline": {"psnr_db": round(psnr_vst, 2), "mean_delta_e00": round(de_vst, 2)},
        "optocalib_restored": {
            "psnr_db": round(psnr_opt, 2),
            "mean_delta_e00": round(de_opt, 2),
            "latency_ms": round(latency_ms, 1),
        },
    }
    with open("benchmarks/demo_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    to_disp = lambda x: np.clip(linear_to_srgb(x), 0.0, 1.0)
    panels = [
        ("Reference (Inverse-ISP -> sRGB)", to_disp(ref)),
        (f"Photon-Starved Input (1/{int(gain)}x)", to_disp(noisy)),
        (f"Naive Gain ({psnr_naive:.2f} dB | dE00 {de_naive:.2f})", to_disp(naive)),
        (f"Anscombe+NLM ({psnr_vst:.2f} dB | dE00 {de_vst:.2f})", to_disp(vst_baseline)),
        (f"OptoCalib ({psnr_opt:.2f} dB | dE00 {de_opt:.2f})", to_disp(restored)),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), dpi=160)
    axes = axes.ravel()
    cy, cx, ch, cw = 180, 320, 90, 110

    for idx, (title, disp_img) in enumerate(panels):
        ax = axes[idx]
        canvas = disp_img.copy()
        crop = canvas[cy:cy + ch, cx:cx + cw]
        zoom = cv2.resize(crop, (cw * 2, ch * 2), interpolation=cv2.INTER_NEAREST)
        canvas[12:12 + ch * 2, canvas.shape[1] - cw * 2 - 12:canvas.shape[1] - 12] = zoom
        cv2.rectangle(canvas, (cx, cy), (cx + cw, cy + ch), (1.0, 0.9, 0.1), 2)
        cv2.rectangle(
            canvas,
            (canvas.shape[1] - cw * 2 - 12, 12),
            (canvas.shape[1] - 12, 12 + ch * 2),
            (1.0, 0.9, 0.1),
            2,
        )
        ax.imshow(canvas)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.axis("off")

    ax_hm = axes[5]
    im = ax_hm.imshow(de_map, cmap="magma", vmin=0.0, vmax=20.0)
    ax_hm.set_title(f"OptoCalib dE00 Error Map (Mean: {de_opt:.2f})", fontsize=10.5, fontweight="bold")
    ax_hm.axis("off")
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)
    cbar.set_label("CIEDE2000 Error (0 - 20)", fontsize=9)

    fig.suptitle(
        "OptoCalib-Lab Low-Light Radiometric Recovery Benchmark (Identical Linear -> sRGB Display Transform)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.015,
        f"Source: NASA Public Domain (rocket) via inverse-sRGB | Poisson-Gaussian noise, sigma = {sigma:.4f}, {int(gain)}x gain, seed = 0. Yellow box: 2x detail crop.",
        ha="center",
        fontsize=9,
        color="#333333",
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig("assets/demo_pipeline.png", dpi=160)
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
