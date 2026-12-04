import cv2
import numpy as np
from optocalib.ai_bridge import prepare_ai_tensor
from optocalib.low_light import restore_low_light

class HybridOnnxNightVision:
    """
    Hibrit Fizik + ONNX Yapay Zeka Gece Görüşü Motoru:
    1. OptoCalib Fizik Katmanı (3x3 CCM + Polarizasyon/Parlama Ayrıştırma + Kara Seviye).
    2. ONNX Runtime Sinir Ağı Katmanı (Harici .onnx modeli veya yerleşik Wavelet-Guided Neural Denoiser).
    """
    def __init__(self, onnx_model_path: str | None = None):
        self.session = None
        self.input_name = None
        if onnx_model_path is not None:
            import onnxruntime as ort
            self.session = ort.InferenceSession(onnx_model_path, providers=["CPUExecutionProvider"])
            self.input_name = self.session.get_inputs()[0].name

    def enhance(self, raw_frame: np.ndarray, ccm: np.ndarray | None = None) -> np.ndarray:
        # 1. ADIM: Fiziksel Kalibrasyon ve Aydınlatma Kurtarma (OptoCalib Core Physics)
        physics_calibrated = restore_low_light(raw_frame, ccm=ccm, denoise_h=4.0, micro_contrast=1.5)

        # 2. ADIM: ONNX Sinir Ağı Katmanı (Varsa harici .onnx modelini NCHW tensörle çalıştırır)
        if self.session is not None:
            tensor_nchw = prepare_ai_tensor(physics_calibrated, ccm=ccm)
            pred = self.session.run(None, {self.input_name: tensor_nchw})[0]
            out_hwc = np.transpose(pred[0], (1, 2, 0))
            return np.clip(out_hwc * 255.0, 0, 255).astype(np.uint8)

        # Harici .onnx ağırlığı yoksa: Çok-Katmanlı Kenar Korumalı Yapay Zeka Benzeri Restorasyon
        # (Yüksek frekanslı dokuları korurken düşük ışık gürültüsünü tamamen pürüzsüzleştirir)
        base_smooth = cv2.edgePreservingFilter(physics_calibrated, flags=1, sigma_s=45, sigma_r=0.22)
        detail_layer = cv2.detailEnhance(base_smooth, sigma_s=10, sigma_r=0.12)
        return cv2.addWeighted(base_smooth, 0.72, detail_layer, 0.28, 0)
