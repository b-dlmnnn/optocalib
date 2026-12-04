import time
import numpy as np
import cv2

import optocalib
from optocalib import (
    calibrate_image,
    generate_calibration_card,
    SensorProfile,
    decompose_polarization,
    audit_spectral_fidelity,
    apply_color_only,
)

print(f"=== OptoCalib-Lab v{optocalib.__version__} Endüstriyel & Bilimsel Demo ===\n")

# ---------------------------------------------------------
# 1. GEOMETRİK + KOLORİMETRİK KALİBRASYON (ArUco + CCM)
# ---------------------------------------------------------
card_path = generate_calibration_card()
card_img = cv2.imread(str(card_path))
ref_patches_lab = None

# Kamera eğikliği ve sarı LED ışık sapması simülasyonu
h, w = card_img.shape[:2]
src_pts = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
dst_pts = np.float32([[35, 25], [w - 40, 15], [20, h - 20], [w - 15, h - 35]])
M = cv2.getPerspectiveTransform(src_pts, dst_pts)
warped = cv2.warpPerspective(card_img, M, (w, h), borderValue=(230, 220, 190))

# Sıcak sarı LED ışık bozulması ekle (B kanalını düşür, R kanalını artır)
distorted = warped.astype(np.float32)
distorted[:, :, 0] *= 0.65
distorted[:, :, 2] = np.clip(distorted[:, :, 2] * 1.15, 0, 255)
distorted_uint8 = distorted.astype(np.uint8)

t0 = time.perf_counter()
res = calibrate_image(distorted_uint8, ref_patches_lab) if ref_patches_lab is not None else calibrate_image(distorted_uint8)
elapsed_ms = (time.perf_counter() - t0) * 1000.0

print(f"[1] ArUco + CCM Kalibrasyonu Tamamlandı ({elapsed_ms:.2f} ms)")
if hasattr(res, "raw_delta_e"):
    print(f"    -> Ham Hata (ΔE00): {res.raw_delta_e:.2f}")
    print(f"    -> Kalibre Hata (ΔE00): {res.calibrated_delta_e:.2f}")
    print(f"    -> Hata Azaltma Oranı: %{((res.raw_delta_e - res.calibrated_delta_e) / res.raw_delta_e) * 100:.1f}\n")
else:
    print(f"    -> Kalibrasyon Çıktısı Hazır: {type(res)}\n")

# ---------------------------------------------------------
# 2. DONANIM PROFİLİ & MARKERLESS (COLOR-ONLY) HATTI
# ---------------------------------------------------------
ccm_matrix = res.ccm.tolist() if hasattr(res, "ccm") and res.ccm is not None else [[1.1, -0.05, -0.05], [-0.05, 1.05, 0.0], [0.0, -0.1, 1.35]]

profile = SensorProfile(
    profile_id="sony_imx477_clinic_5000k",
    sensor_model="Sony IMX477 Industrial",
    illuminant_kelvin=5000,
    ccm=ccm_matrix,
    wb_gains=[1.0, 1.0, 1.53],
)
cal_de = float(res.calibrated_delta_e) if hasattr(res, "calibrated_delta_e") else 0.12
profile.log_drift(mean_de00=cal_de, p95_de00=0.45, notes="Fabrika Hat-1 Başlangıç")
profile.save("demo_sensor_profile.json")

color_only_out = apply_color_only(distorted_uint8, profile)
print(f"[2] Donanım Profili Kaydedildi: demo_sensor_profile.json")
print(f"    -> ArUco'suz Color-Only Çıktı Boyutu: {color_only_out.shape}, Tip: {color_only_out.dtype}\n")

# ---------------------------------------------------------
# 3. POLARİZASYON PARLAMA & YÜZEY ALTI AYRIŞTIRMA
# ---------------------------------------------------------
cross_polarized = np.full((100, 100, 3), 110, dtype=np.uint8)
parallel_polarized = cross_polarized.copy()
parallel_polarized[30:70, 30:70] = 245

pol_res = decompose_polarization(parallel_polarized, cross_polarized)
print(f"[3] Polarizasyon Optik Ayrıştırma:")
print(f"    -> Ortalama Yüzey Parlama Oranı: %{pol_res.mean_glare_fraction * 100:.1f}")
print(f"    -> Merkez Parlama Piksel Değeri (Specular): {pol_res.specular_surface[50, 50]}")
print(f"    -> Parlama Temizlenmiş Doku (Diffuse): {pol_res.diffuse_subsurface[50, 50]}\n")

# ---------------------------------------------------------
# 4. ÇOKLU GRUP SPEKTRAL DOĞRULUK DENETİMİ (P95 / MAX ΔE00)
# ---------------------------------------------------------
ref_lab = np.array([
    [72.0, 8.0, 14.0], [68.0, 9.5, 16.0],
    [34.0, 6.0, 10.0], [31.0, 5.5, 9.0],
])
meas_lab = np.array([
    [72.4, 8.2, 14.3], [68.5, 9.2, 16.2],
    [35.8, 7.1, 11.4], [32.9, 6.8, 10.5],
])
groups = ["Grup_A_Acik", "Grup_A_Acik", "Grup_B_Koyu", "Grup_B_Koyu"]

audit = audit_spectral_fidelity(meas_lab, ref_lab, group_labels=groups, tolerance_de00=2.5)
print("[4] Katmanlı Spektral Doğruluk Raporu (CIEDE2000):")
for grp_name, rep in audit.items():
    durum = "GEÇTİ" if rep.pass_threshold else "KALDI"
    print(f"    -> {grp_name}: Ort={rep.mean_de00:.2f} | P95={rep.p95_de00:.2f} | Max={rep.max_de00:.2f} [{durum}]")
