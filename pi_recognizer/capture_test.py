"""Capture our own test photos with the Arducam (run on the Pi, works over SSH).

    python capture_test.py --label three --tag 1m --n 20

Saves data/arducam_test/<label>/<label>_<tag>_<k>.jpg . Hold the gesture
after the countdown; one photo every --interval seconds. Move the hand a
little between shots (angle, left/right hand) so the test set is varied.
Use --tag for the distance (e.g. 0.5m, 1m, 2m) to get the distance sweep.
"""
import argparse
import os
import time

from PIL import Image

import gesture_lib as gl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, choices=gl.CLASSES)
    ap.add_argument("--tag", default="1m", help="distance or condition, no underscores")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--interval", type=float, default=0.7)
    ap.add_argument("--countdown", type=int, default=3)
    ap.add_argument("--out", default="data/arducam_test")
    ap.add_argument("--backend", default="auto", choices=["auto", "picamera2", "pipe", "rpicam", "opencv"])
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 180],
                    help="180 if the camera is mounted upside down")
    a = ap.parse_args()

    d = os.path.join(a.out, a.label)
    os.makedirs(d, exist_ok=True)
    start = len([f for f in os.listdir(d) if f.startswith(f"{a.label}_{a.tag}_")])
    cam = gl.Camera(a.backend, rotate=a.rotate)
    try:
        for s in range(a.countdown, 0, -1):
            print(f"Show '{a.label}' at {a.tag} in {s}...")
            time.sleep(1)
        for k in range(a.n):
            rgb = cam.read_rgb()
            p = os.path.join(d, f"{a.label}_{a.tag}_{start + k:03d}.jpg")
            Image.fromarray(rgb).save(p, quality=92)
            print(f"  saved {p}")
            time.sleep(a.interval)
    finally:
        cam.close()


if __name__ == "__main__":
    main()
