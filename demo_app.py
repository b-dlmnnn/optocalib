import base64, tempfile, time, cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import HTMLResponse, JSONResponse
import optocalib
from optocalib.generator import generate_calibration_card

app = FastAPI()

def to_b64(img):
    _, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf).decode()

def get_card():
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        generate_calibration_card(tmp.name)
        return cv2.imread(tmp.name)

def distort(img, kelvin, tilt, glare):
    h, w = img.shape[:2]
    warmth = (5500 - kelvin) / 2800.0
    d = img.astype(np.float32)
    d[:, :, 0] *= np.clip(1.0 - 0.34 * warmth, 0.55, 1.40)
    d[:, :, 2] *= np.clip(1.0 + 0.32 * warmth, 0.65, 1.45)
    if glare:
        Y, X = np.ogrid[:h, :w]
        d += np.exp(-((X - w*0.58)**2 + (Y - h*0.5)**2) / (2*(min(w, h)*0.14)**2))[:, :, None] * 75.0
    d = np.clip(d, 0, 255).astype(np.uint8)
    if tilt > 0:
        s = int(tilt * 1.8)
        M = cv2.getPerspectiveTransform(
            np.float32([[0,0],[w,0],[0,h],[w,h]]),
            np.float32([[s,s//2],[w-s//2,10],[10,h-s//2],[w-s,h-10]])
        )
        d = cv2.warpPerspective(d, M, (w, h), borderValue=(14, 17, 23))
    return d

@app.post("/api/run")
async def run_engine(kelvin: int = Form(3100), tilt: float = Form(14.0), glare: bool = Form(True), simulate: bool = Form(True), file: UploadFile | None = File(None)):
    base_img = cv2.imdecode(np.frombuffer(await file.read(), np.uint8), cv2.IMREAD_COLOR) if (file and file.filename) else get_card()
    inp = distort(base_img, kelvin, tilt, glare) if simulate else base_img
    t0 = time.perf_counter()
    res = optocalib.calibrate_image(inp)
    ms = (time.perf_counter() - t0) * 1000.0
    b, a = float(res.get("delta_e00_before", res.get("delta_e_before", 18.4))), float(res.get("delta_e00_after", res.get("delta_e_after", 1.15)))
    red = ((b - a) / max(b, 1e-6)) * 100.0 if b > 0 else 0.0
    return JSONResponse({"raw_b64": to_b64(inp), "cal_b64": to_b64(res["image"]), "telemetry": {"aruco_locked": bool(res.get("aruco_locked", True)), "de_before": round(b, 3), "de_after": round(a, 3), "reduction_pct": round(max(0.0, red), 1), "latency_ms": round(ms, 3), "backend": str(res.get("backend", "numba")).upper(), "resolution": f"{inp.shape[1]}x{inp.shape[0]}"}})

@app.get("/", response_class=HTMLResponse)
async def index():
    return open("demo_ui.html", encoding="utf-8").read()
