"""Live gesture recognition on the Pi (also works on the Mac webcam).

    python live_demo.py                  # camera stream, prints each new gesture
    python live_demo.py --image hand.jpg # one photo -> print the prediction
    python live_demo.py --mac 192.168.1.20   # also send each gesture to the MacBook

A gesture is reported only when the same class wins --stable frames in a
row with confidence >= --min-conf, so single noisy frames do not trigger
commands. The 'none' class never triggers. Prints FPS and per-frame latency.
By default a closed hand seen by the finger-count rule is forced to 'none'
(gesture_lib.hybrid_predict); --mlp-only turns that off.
"""
import argparse
import time
from collections import deque

import numpy as np
from PIL import Image

import gesture_lib as gl
from mac_link import MacLink, GESTURE_TO_ACTION


def predict_image(path, rotate=0):
    lm = gl.make_landmarker("image")
    mlp = gl.NumpyMLP()
    rgb = np.array(Image.open(path).convert("RGB"))
    if rotate == 180:
        rgb = np.ascontiguousarray(rgb[::-1, ::-1])
    t0 = time.perf_counter()
    pts = gl.detect_landmarks(lm, rgb)
    if pts is None:
        print("No hand detected")
        return
    f = gl.normalize(pts)
    (label,), _ = mlp.predict(f)
    probs = mlp.predict_proba(f)[0]
    ms = (time.perf_counter() - t0) * 1000
    print(f"Prediction: {label}   ({ms:.0f} ms, rule baseline says {gl.rule_predict(f)[0]})")
    for c, p in sorted(zip(mlp.classes, probs), key=lambda x: -x[1]):
        print(f"  {c:6s} {p:.3f}")


def run_stream(a):
    lm = gl.make_landmarker("video", min_conf=0.4)
    mlp = gl.NumpyMLP()
    cam = gl.Camera(a.backend, size=(a.width, a.height), rotate=a.rotate)
    link = MacLink(a.mac, a.port) if a.mac else None
    hist = deque(maxlen=a.stable)
    last_emitted, t_start, n, lat = None, time.perf_counter(), 0, deque(maxlen=30)
    print("Running. Ctrl+C to stop.")
    try:
        while True:
            rgb = cam.read_rgb()
            t0 = time.perf_counter()
            pts = gl.detect_landmarks(lm, rgb, timestamp_ms=t0 * 1000)
            if pts is None:
                label, conf = "none", 1.0
                raw = "no hand"
            else:
                f = gl.normalize(pts)
                (label,), (conf,) = mlp.predict(f) if a.mlp_only else gl.hybrid_predict(mlp, f)
                raw = f"hand -> {label} {conf:.2f}"
            lat.append((time.perf_counter() - t0) * 1000)
            hist.append(label if conf >= a.min_conf else "none")
            n += 1

            if len(hist) == hist.maxlen and len(set(hist)) == 1:
                g = hist[0]
                if g != last_emitted:
                    last_emitted = g
                    if g != "none":
                        print(f"[{time.strftime('%H:%M:%S')}] GESTURE: {g}")
                        if link is not None:
                            sent = link.send_gesture(g)
                            print(f"    -> Mac: {GESTURE_TO_ACTION[g]} {'sent' if sent else 'NOT sent'}")
            if n % 8 == 0:
                fps = n / (time.perf_counter() - t_start)
                print(f"  fps {fps:.1f} | per-frame latency {np.median(lat):.0f} ms | now: {raw}")
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()
        if link is not None:
            link.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--mac", help="MacBook IP; if set, confirmed gestures are sent to gesture_server")
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--mlp-only", action="store_true",
                    help="use the MLP alone (no closed-hand -> none rule)")
    ap.add_argument("--stable", type=int, default=3, help="frames in a row to confirm")
    ap.add_argument("--min-conf", type=float, default=0.7)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--backend", default="auto", choices=["auto", "picamera2", "pipe", "rpicam", "opencv"])
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 180],
                    help="180 if the camera is mounted upside down")
    a = ap.parse_args()
    predict_image(a.image, a.rotate) if a.image else run_stream(a)
