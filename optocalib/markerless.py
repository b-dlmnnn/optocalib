import numpy as np
import cv2

def estimate_markerless_illuminant(image_bgr: np.ndarray) -> dict:
    """
    Markerless self-calibration fallback using Gray-Edge (second-order spatial derivative)
    illuminant estimation when physical ArUco targets are absent.
    """
    img = image_bgr.astype(np.float32) / 255.0
    blurred = cv2.GaussianBlur(img, (5, 5), 1.2)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx**2 + gy**2)

    # Minkowski norm (p=6) on gradient edges suppresses flat colored surfaces
    illuminant = np.power(np.mean(np.power(grad_mag + 1e-5, 6), axis=(0, 1)), 1.0 / 6.0)
    illuminant /= (np.linalg.norm(illuminant) + 1e-6)
    gains = (1.0 / np.sqrt(3.0)) / (illuminant + 1e-5)

    corrected = np.clip(img * gains[None, None, :], 0.0, 1.0)
    return {
        "image": (corrected * 255.0).astype(np.uint8),
        "estimated_illuminant_bgr": illuminant.tolist(),
        "channel_gains": gains.tolist()
    }
