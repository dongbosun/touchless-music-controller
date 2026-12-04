"""Tiny camera server: grabs frames with picamera2 and writes them to stdout
as a stream of JPEGs. Run with the SYSTEM Python (the one that has
python3-picamera2); gesture_lib.Camera(backend="pipe") starts it for you, so
the Python 3.12 venv with mediapipe can still read the Pi camera.

    /usr/bin/python3 cam_stream.py --width 640 --height 480 > frames.mjpg
"""
import argparse
import io
import sys

from picamera2 import Picamera2
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--width", type=int, default=640)
ap.add_argument("--height", type=int, default=480)
a = ap.parse_args()

cam = Picamera2()
cam.configure(cam.create_preview_configuration(
    main={"size": (a.width, a.height), "format": "RGB888"}))
cam.start()
out = sys.stdout.buffer
try:
    while True:
        frame = cam.capture_array()[:, :, ::-1]  # "RGB888" is BGR in memory -> RGB
        buf = io.BytesIO()
        Image.fromarray(frame).save(buf, format="JPEG", quality=90)
        out.write(buf.getvalue())
        out.flush()
except (BrokenPipeError, KeyboardInterrupt):
    pass
finally:
    cam.stop()
