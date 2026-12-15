"""Live Webcam Material, Surface Wetness & Penumbra Shadow Lab for OptoCalib-Lab.
Press 'q' in the video window to exit.
"""
import cv2
import numpy as np
from optocalib import estimate_material_signature

def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Webcam could not be opened. Grant camera permission in macOS Settings.")

    baseline = None
    fast_ema = None
    print("[INFO] OptoCalib-Lab Live Physics Experiment started. Press 'q' to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # 1. Center ROI: OptoCalib-Lab Fresnel Material & Wetness Fingerprinting
        cx1, cy1, cx2, cy2 = int(w * 0.34), int(h * 0.22), int(w * 0.66), int(h * 0.60)
        roi_rgb = cv2.cvtColor(frame[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2RGB)
        sig = estimate_material_signature(roi_rgb)

        mat_color = (56, 189, 248)
        if sig.dominant_class == "WET_SURFACE":
            mat_color = (250, 204, 21)
        elif sig.dominant_class == "METALLIC_SPECULAR":
            mat_color = (192, 132, 252)
        elif sig.dominant_class == "ORGANIC_SUBSURFACE":
            mat_color = (74, 222, 128)

        cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), mat_color, 2)
        cv2.putText(
            frame,
            f"Material: {sig.dominant_class} | Wet: {sig.wetness_index*100:.0f}% | Metal: {sig.metallic_index*100:.0f}%",
            (max(12, cx1 - 60), cy1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            mat_color,
            2,
        )

        # 2. Bottom Floor/Wall Strip: Penumbra Radiometric Shadow Shift
        strip = frame[int(h * 0.72) : int(h * 0.92), int(w * 0.15) : int(w * 0.85)]
        gray_strip = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        profile = cv2.resize(gray_strip, (128, 1), interpolation=cv2.INTER_AREA).flatten()

        if baseline is None:
            baseline = profile.copy()
            fast_ema = profile.copy()

        fast_ema = 0.35 * profile + 0.65 * fast_ema
        diff = np.abs(fast_ema - baseline)
        baseline = 0.96 * baseline + 0.04 * fast_ema
        penumbra_prob = float(np.clip((np.mean(diff) - 0.003) / 0.018, 0.0, 1.0))

        bar_color = (45, 45, 245) if penumbra_prob > 0.45 else (80, 220, 120)
        cv2.rectangle(frame, (int(w * 0.15), int(h * 0.72)), (int(w * 0.85), int(h * 0.92)), bar_color, 2)
        cv2.putText(
            frame,
            f"Penumbra Shadow Shift (NLOS Motion): {penumbra_prob*100:.0f}%",
            (int(w * 0.15), int(h * 0.70)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            bar_color,
            2,
        )

        cv2.imshow("OptoCalib-Lab Live Physics Experiment (Press 'q' to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
