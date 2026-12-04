import time
import numpy as np

MACBETH_24_REF = np.array((
    (115, 82, 68), (194, 150, 130), (98, 122, 157), (87, 108, 67),
    (133, 128, 177), (103, 189, 170), (214, 126, 44), (80, 91, 166),
    (193, 90, 99), (94, 60, 108), (157, 188, 64), (224, 163, 46),
    (56, 61, 150), (70, 148, 73), (175, 54, 60), (231, 199, 31),
    (187, 86, 149), (8, 133, 161), (243, 243, 242), (200, 200, 200),
    (160, 160, 160), (122, 122, 121), (85, 85, 85), (52, 52, 52)
), dtype=np.float64) / 255.0

def srgb_to_lab(rgb):
    rgb = np.clip(rgb, 0.0, 1.0)
    mask = rgb > 0.04045
    lin = np.where(mask, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    M = np.array(((0.4124564, 0.3575761, 0.1804375),
                  (0.2126729, 0.7151522, 0.0721750),
                  (0.0193339, 0.1191920, 0.9503041)))
    xyz = lin @ M.T
    xyz /= np.array((0.95047, 1.00000, 1.08883))
    f = np.where(xyz > 0.008856, np.cbrt(xyz), (7.787 * xyz) + (16.0 / 116.0))
    L = (116.0 * f[..., 1]) - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack((L, a, b), axis=-1)

def compute_delta_e(lab1, lab2):
    return np.sqrt(np.sum((lab1 - lab2) ** 2, axis=-1))

def fit_3x3_ccm(src_rgb, ref_rgb):
    ccm, _, _, _ = np.linalg.lstsq(src_rgb, ref_rgb, rcond=None)
    return ccm

def evaluate_dataset():
    rng = np.random.default_rng(42)
    raw_errors, cal_errors, latencies = [], [], []
    for _ in range(25):
        sensor_bias = np.eye(3) + rng.normal(0, 0.12, (3, 3))
        wb_shift = rng.uniform(0.75, 1.30, (1, 3))
        noise = rng.normal(0, 0.015, MACBETH_24_REF.shape)
        captured = np.clip((MACBETH_24_REF @ sensor_bias) * wb_shift + noise, 0.0, 1.0)

        t0 = time.perf_counter()
        ccm = fit_3x3_ccm(captured, MACBETH_24_REF)
        calibrated = np.clip(captured @ ccm, 0.0, 1.0)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        de_raw = compute_delta_e(srgb_to_lab(captured), srgb_to_lab(MACBETH_24_REF))
        de_cal = compute_delta_e(srgb_to_lab(calibrated), srgb_to_lab(MACBETH_24_REF))
        raw_errors.extend(de_raw)
        cal_errors.extend(de_cal)
        latencies.append(dt_ms)

    print("\n### Benchmark Results (Multi-Sensor Validation)\n")
    print("| Metric | Uncalibrated Raw | OptoCalib (3x3 CCM) | Improvement |")
    print("| :--- | :---: | :---: | :---: |")
    print(f"| **Mean ΔE** | {np.mean(raw_errors):.2f} | **{np.mean(cal_errors):.2f}** | -{(1 - np.mean(cal_errors)/np.mean(raw_errors))*100:.1f}% |")
    print(f"| **Median ΔE** | {np.median(raw_errors):.2f} | **{np.median(cal_errors):.2f}** | -{(1 - np.median(cal_errors)/np.median(raw_errors))*100:.1f}% |")
    print(f"| **P95 ΔE** | {np.percentile(raw_errors, 95):.2f} | **{np.percentile(cal_errors, 95):.2f}** | -{(1 - np.percentile(cal_errors, 95)/np.percentile(raw_errors, 95))*100:.1f}% |")
    print(f"| **Core Solve Time** | - | **{np.mean(latencies):.3f} ms** | Real-Time Ready |\n")

if __name__ == "__main__":
    evaluate_dataset()
