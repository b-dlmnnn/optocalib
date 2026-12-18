import json
import platform
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import data
from optocalib.low_light import recover_photon_starved_color
from optocalib.colorimetry import linear_to_srgb, bgr_to_lab, delta_e00

def build_100_image_corpus(crop_size: int = 256) -> list[np.ndarray]:
    """Build 100 diverse linear-radiance crops from Public Domain imagery (scikit-image)."""
    sources = [
        data.rocket(),
        data.astronaut(),
        data.chelsea(),
        data.coffee(),
        data.immunohistochemistry(),
        data.retina(),
        data.hubble_deep_field(),
        data.stereo_motorcycle()[0],
    ]
    rng = np.random.default_rng(2026)
    crops: list[np.ndarray] = []
    while len(crops) < 100:
        img = sources[len(crops) % len(sources)]
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        h, w, _ = img.shape
        if h < crop_size or w < crop_size:
            img = cv2.resize(img, (max(w, crop_size), max(h, crop_size)), interpolation=cv2.INTER_AREA)
            h, w, _ = img.shape
        y0 = int(rng.integers(0, h - crop_size + 1))
        x0 = int(rng.integers(0, w - crop_size + 1))
        rgb = img[y0:y0 + crop_size, x0:x0 + crop_size, :3].astype(np.float32) / 255.0
        lin = np.where(rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4))
        crops.append(np.clip(lin.astype(np.float32), 0.0, 1.0))
    return crops

def simulate_noise(ref_lin: np.ndarray, gain: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    starved = ref_lin / gain
    peak = 1200.0
    shot = rng.poisson(np.clip(starved, 0.0, 1.0) * peak).astype(np.float32) / peak
    read = rng.normal(0.0, sigma, size=ref_lin.shape).astype(np.float32)
    return np.clip(shot + read, 0.0, 1.0)

def eval_pair(ref_lin: np.ndarray, est_lin: np.ndarray) -> tuple[float, float, float, float]:
    ref_srgb = np.clip(linear_to_srgb(ref_lin), 0.0, 1.0)
    est_srgb = np.clip(linear_to_srgb(est_lin), 0.0, 1.0)
    mse = float(np.mean((ref_srgb - est_srgb) ** 2))
    psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-12)))

    # Subsample stride 2 for fast exact CIEDE2000 audit across 100 frames
    ref_bgr = (ref_srgb[::4, ::4, ::-1] * 255.0).astype(np.uint8)
    est_bgr = (est_srgb[::4, ::4, ::-1] * 255.0).astype(np.uint8)
    ref_lab = bgr_to_lab(ref_bgr)
    est_lab = bgr_to_lab(est_bgr)
    de = np.array([delta_e00(p1, p2) for p1, p2 in zip(ref_lab.reshape(-1, 3), est_lab.reshape(-1, 3))], dtype=np.float32)

    lum = 0.2126 * ref_lin[::4, ::4, 0] + 0.7152 * ref_lin[::4, ::4, 1] + 0.0722 * ref_lin[::4, ::4, 2]
    dark_mask = lum.reshape(-1) < 0.15
    bright_mask = ~dark_mask
    de_dark = float(np.mean(de[dark_mask])) if np.any(dark_mask) else float(np.mean(de))
    de_bright = float(np.mean(de[bright_mask])) if np.any(bright_mask) else float(np.mean(de))
    return psnr, float(np.mean(de)), de_dark, de_bright

def gray_world_wb(img: np.ndarray) -> np.ndarray:
    means = np.mean(img, axis=(0, 1))
    gray = float(np.mean(means))
    gains = gray / np.maximum(means, 1e-6)
    return np.clip(img * gains[None, None, :], 0.0, 1.0)

def anscombe_nlm(noisy: np.ndarray, gain: float) -> np.ndarray:
    naive = np.clip(noisy * gain, 0.0, 1.0)
    ansc = 2.0 * np.sqrt(np.maximum(naive + 3.0 / 8.0, 0.0))
    mx = max(float(np.max(ansc)), 1e-6)
    u8 = np.clip((ansc / mx) * 255.0, 0, 255).astype(np.uint8)
    den = cv2.fastNlMeansDenoisingColored(u8, None, 10, 10, 7, 21)
    ansc_den = (den.astype(np.float32) / 255.0) * mx
    return np.clip((ansc_den / 2.0) ** 2 - 3.0 / 8.0, 0.0, 1.0)

def ci95(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), float(1.96 * np.std(arr, ddof=1) / np.sqrt(len(arr)))

def main() -> None:
    sigma = 0.0020
    gains = [4.0, 12.0, 32.0]
    corpus = build_100_image_corpus(256)
    rng = np.random.default_rng(0)

    methods = ["naive_gain", "gray_world", "anscombe_nlm", "optocalib_no_chroma", "optocalib_full"]
    results: dict = {
        "num_images": len(corpus),
        "crop_resolution": "256x256",
        "noise_sigma": sigma,
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "python_version": platform.python_version(),
        },
        "gains": {},
    }

    for g in gains:
        print(f"Evaluating gain {int(g)}x across 100 images...", flush=True)
        metrics_acc = {m: {"psnr": [], "de00": [], "de00_dark": [], "de00_bright": []} for m in methods}
        for ref in corpus:
            noisy = simulate_noise(ref, g, sigma, rng)
            naive = np.clip(noisy * g, 0.0, 1.0)
            preds = {
                "naive_gain": naive,
                "gray_world": gray_world_wb(naive),
                "anscombe_nlm": anscombe_nlm(noisy, g),
                "optocalib_no_chroma": np.clip(recover_photon_starved_color(noisy, gain=g, read_noise_sigma=sigma, chroma_preserve=0.0), 0.0, 1.0),
                "optocalib_full": np.clip(recover_photon_starved_color(noisy, gain=g, read_noise_sigma=sigma, chroma_preserve=0.95), 0.0, 1.0),
            }
            for m, est in preds.items():
                psnr, de, de_d, de_b = eval_pair(ref, est)
                metrics_acc[m]["psnr"].append(psnr)
                metrics_acc[m]["de00"].append(de)
                metrics_acc[m]["de00_dark"].append(de_d)
                metrics_acc[m]["de00_bright"].append(de_b)

        results["gains"][f"{int(g)}x"] = {}
        for m in methods:
            p_m, p_ci = ci95(metrics_acc[m]["psnr"])
            d_m, d_ci = ci95(metrics_acc[m]["de00"])
            dd_m, _ = ci95(metrics_acc[m]["de00_dark"])
            db_m, _ = ci95(metrics_acc[m]["de00_bright"])
            results["gains"][f"{int(g)}x"][m] = {
                "psnr_mean": round(p_m, 2),
                "psnr_ci95": round(p_ci, 2),
                "de00_mean": round(d_m, 2),
                "de00_ci95": round(d_ci, 2),
                "de00_dark_regions": round(dd_m, 2),
                "de00_bright_regions": round(db_m, 2),
            }

    # Latency profiling (N=50 runs at 864x486 after JIT warm-up)
    bench_frame = np.random.default_rng(1).uniform(0.0, 0.08, size=(486, 864, 3)).astype(np.float32)
    _ = recover_photon_starved_color(bench_frame, gain=12.0, read_noise_sigma=sigma)
    latencies = []
    for _ in range(50):
        t0 = time.perf_counter()
        _ = recover_photon_starved_color(bench_frame, gain=12.0, read_noise_sigma=sigma)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    results["latency_864x486_n50"] = {
        "median_ms": round(float(np.median(latencies)), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "min_ms": round(float(np.min(latencies)), 2),
    }

    with open("benchmarks/p1_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Plot 95% CI curves across gains
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    x = np.arange(len(gains))
    labels_map = {
        "naive_gain": ("Naive Gain", "#888888", "--"),
        "gray_world": ("Gray World WB", "#d95f02", "-."),
        "anscombe_nlm": ("Anscombe + NLM", "#1b9e77", ":"),
        "optocalib_no_chroma": ("OptoCalib (No Chroma Pres.)", "#7570b3", "--"),
        "optocalib_full": ("OptoCalib (Full Pipeline)", "#e7298a", "-"),
    }
    for m, (lbl, col, ls) in labels_map.items():
        p_means = [results["gains"][f"{int(g)}x"][m]["psnr_mean"] for g in gains]
        p_cis = [results["gains"][f"{int(g)}x"][m]["psnr_ci95"] for g in gains]
        d_means = [results["gains"][f"{int(g)}x"][m]["de00_mean"] for g in gains]
        d_cis = [results["gains"][f"{int(g)}x"][m]["de00_ci95"] for g in gains]
        ax1.errorbar(x, p_means, yerr=p_cis, label=lbl, color=col, linestyle=ls, marker="o", capsize=4, linewidth=2)
        ax2.errorbar(x, d_means, yerr=d_cis, label=lbl, color=col, linestyle=ls, marker="s", capsize=4, linewidth=2)

    for ax, ylabel, title in [
        (ax1, "PSNR (dB, Higher is Better)", "Signal Fidelity across Gain Regimes (N=100, 95% CI)"),
        (ax2, "Mean CIEDE2000 ΔE00 (Lower is Better)", "Color Error across Gain Regimes (N=100, 95% CI)"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels(["4x Gain", "12x Gain", "32x Gain"])
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig("assets/p1_gain_curves.png", dpi=160)
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
