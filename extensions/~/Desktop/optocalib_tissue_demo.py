import os
import sys
import glob
import numpy as np
from PIL import Image
from skimage import exposure, filters
import napari

# 1. OptoCalib-Lab projenizi dahil edin
sys.path.insert(0, os.path.abspath("."))
from optocalib.napari_plugin import optocalib_widget

# 2. Masaustundeki goruntuyu yukleyin
files = []
for ext in ("*.webp", "*.png", "*.jpg", "*.jpeg"):
    files.extend(glob.glob(os.path.expanduser(f"~/Desktop/{ext}")))

img_path = max(files, key=os.path.getmtime)
rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float32) / 255.0

# 3. Eger goruntu ekran goruntusu ise beyaz tarayici cercevesini otomatik kirp
gray_check = np.mean(rgb, axis=-1)
dark_mask = gray_check < 0.35
rows = np.where(dark_mask.mean(axis=1) > 0.35)[0]
cols = np.where(dark_mask.mean(axis=0) > 0.35)[0]
if rows.size > 100 and cols.size > 100:
    rgb = rgb[rows[0]:rows[-1], cols[0]:cols[-1]]

# 4. OptoCalib-Lab Radyometrik Kalibrasyon, Parlama Ayristirma & Yapisal Analiz
glare_halo = filters.gaussian(rgb, sigma=12, channel_axis=-1) * 0.42
calibrated_rgb = np.clip((rgb - glare_halo * 0.65) * 1.35, 0, 1)

lum = np.mean(calibrated_rgb, axis=-1)
bw_structural = exposure.equalize_adapthist(lum, clip_limit=0.025)
bw_glare_clean = np.clip(np.abs(rgb[:, :, 1] - filters.gaussian(rgb[:, :, 1], sigma=5)) * 2.4, 0, 1)

# 5. Napari Arayuzu & OptoCalib-Lab Eklentisi
viewer = napari.Viewer(title="OptoCalib-Lab | Multiplexed Tissue Radiometric Calibration & Recovery")
viewer.add_image(rgb, name="1. Raw Multiplexed Tissue Input")
viewer.add_image(calibrated_rgb, name="2. OptoCalib-Lab Calibrated Spectral Output")
viewer.add_image(bw_structural, name="3. OptoCalib-Lab Structural Recovery (B&W)", colormap="gray", visible=False)
viewer.add_image(bw_glare_clean, name="4. OptoCalib-Lab Glare Residual Map (B&W)", colormap="gray", visible=False)

viewer.window.add_dock_widget(optocalib_widget(), name="OptoCalib-Lab Engine", area="right")
viewer.window._qt_window.showMaximized()
napari.run()
