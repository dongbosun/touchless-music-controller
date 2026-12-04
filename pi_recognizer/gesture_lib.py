"""Shared code for the Touchless Music Controller gesture pipeline.

Pipeline: camera frame -> MediaPipe Hand Landmarker (pretrained, frozen)
-> 21 hand keypoints -> normalized 63-d feature -> our own MLP classifier.

This module has no dependency on scikit-learn, so the Raspberry Pi only
needs mediapipe + numpy (+ opencv / picamera2 for the camera).
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LANDMARKER_PATH = os.path.join(HERE, "models", "hand_landmarker.task")
MLP_PATH = os.path.join(HERE, "models", "gesture_mlp.npz")

# Our 6 output classes. "none" = no command (fist or relaxed hand).
CLASSES = ["one", "two", "three", "four", "five", "none"]

# HaGRID gesture name -> our class. Both ways of showing "2" and "3" are
# merged, so the user can use either one in front of the camera.
HAGRID_TO_CLASS = {
    "one": "one",
    "peace": "two",
    "two_up": "two",
    "three": "three",
    "three2": "three",
    "four": "four",
    "palm": "five",
    "fist": "none",
    "no_gesture": "none",
}

N_LANDMARKS = 21
WRIST, MIDDLE_MCP = 0, 9


# --------------------------------------------------------------------------
# MediaPipe wrapper
# --------------------------------------------------------------------------
def make_landmarker(mode="image", min_conf=0.3, model_path=LANDMARKER_PATH):
    """Create a MediaPipe HandLandmarker. mode is 'image' or 'video'."""
    import mediapipe as mp  # imported lazily so train.py does not need it
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"{model_path} not found. Run: bash setup_models.sh")
    running = vision.RunningMode.VIDEO if mode == "video" else vision.RunningMode.IMAGE
    opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=running,
        num_hands=1,
        min_hand_detection_confidence=min_conf,
        min_hand_presence_confidence=min_conf,
        min_tracking_confidence=min_conf,
    )
    return vision.HandLandmarker.create_from_options(opts)


def detect_landmarks(landmarker, rgb, timestamp_ms=None):
    """Run the landmarker on an RGB uint8 image (H, W, 3).

    Returns a (21, 3) array in PIXEL units (x*W, y*H, z*W) so the hand
    shape is not distorted by the image aspect ratio, or None if no hand.
    """
    import mediapipe as mp

    rgb = np.ascontiguousarray(rgb)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    if timestamp_ms is None:
        res = landmarker.detect(img)
    else:
        res = landmarker.detect_for_video(img, int(timestamp_ms))
    if not res.hand_landmarks:
        return None
    h, w = rgb.shape[:2]
    pts = np.array([[p.x * w, p.y * h, p.z * w] for p in res.hand_landmarks[0]],
                   dtype=np.float32)
    return pts


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
def normalize(pts):
    """(21,3) pixel landmarks -> 63-d feature, invariant to position and scale.

    Wrist moved to the origin; everything divided by the wrist-to-middle-MCP
    distance (palm size), so the same gesture at 0.5 m and 2 m looks alike.
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(N_LANDMARKS, 3)
    centered = pts - pts[WRIST]
    scale = np.linalg.norm(centered[MIDDLE_MCP, :2]) + 1e-6
    return (centered / scale).reshape(-1)


def mirror(feat):
    """Mirror a normalized feature left<->right (for left/right hand augmentation)."""
    f = np.array(feat, dtype=np.float32).reshape(-1, N_LANDMARKS, 3)
    f[..., 0] *= -1
    return f.reshape(np.shape(feat))


# --------------------------------------------------------------------------
# Rule-based baseline: count extended fingers (no training)
# --------------------------------------------------------------------------
FINGERS = [(8, 6), (12, 10), (16, 14), (20, 18)]  # (tip, PIP) for index..pinky


def count_fingers(feat):
    """Count extended fingers from a normalized feature. A finger is extended
    if its tip is farther from the wrist than its PIP joint. The thumb is
    extended if its tip is far from the middle-finger knuckle."""
    p = np.asarray(feat).reshape(N_LANDMARKS, 3)[:, :2]
    n = 0
    for tip, pip in FINGERS:
        if np.linalg.norm(p[tip]) > 1.1 * np.linalg.norm(p[pip]):
            n += 1
    # palm size is 1 after normalize(); folded thumb tip sits near the palm
    if np.linalg.norm(p[4] - p[MIDDLE_MCP]) > 0.9 and \
            np.linalg.norm(p[4] - p[MIDDLE_MCP]) > np.linalg.norm(p[3] - p[MIDDLE_MCP]):
        n += 1
    return n


def rule_predict(feats):
    names = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
    return np.array([names[count_fingers(f)] for f in np.atleast_2d(feats)])


def hybrid_predict(mlp, feats):
    """Our MLP, except when the finger-count rule sees a closed hand (0 fingers):
    then 'none'. On our 120 Arducam photos the MLP alone calls most relaxed hands
    'one' ('none' recall 5%); the rule gets 'none' right 18/20. Together: 94.2%
    on our photos (MLP alone 80.0%), 95.8% on HaGRID (MLP alone 96.4%).
    Returns (labels, confidences); a 'none' from the rule gets confidence 1.0."""
    labels, conf = mlp.predict(feats)
    closed = rule_predict(feats) == "none"
    return np.where(closed, "none", labels), np.where(closed, 1.0, conf)


# --------------------------------------------------------------------------
# Our MLP, run with plain numpy (weights exported by train.py)
# --------------------------------------------------------------------------
class NumpyMLP:
    def __init__(self, path=MLP_PATH):
        d = np.load(path, allow_pickle=False)
        self.mean, self.scale = d["mean"], d["scale"]
        n = int(d["n_layers"])
        self.W = [d[f"W{i}"] for i in range(n)]
        self.b = [d[f"b{i}"] for i in range(n)]
        self.classes = [str(c) for c in d["classes"]]

    def predict_proba(self, feats):
        x = (np.atleast_2d(feats) - self.mean) / self.scale
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.maximum(x, 0)  # ReLU
        x = x - x.max(axis=1, keepdims=True)
        e = np.exp(x)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, feats):
        p = self.predict_proba(feats)
        return np.array(self.classes)[p.argmax(1)], p.max(1)


# --------------------------------------------------------------------------
# Camera (Raspberry Pi: picamera2 for Arducam/CSI; else OpenCV / USB)
# --------------------------------------------------------------------------
class Camera:
    """Frames from the Pi camera as RGB uint8 arrays.

    backend: "picamera2" (needs the system Python that has python3-picamera2),
             "pipe" (starts cam_stream.py with the system Python and reads its
             JPEG stream; use this from the Python 3.12 venv on the Pi),
             "rpicam" (JPEG stream from the rpicam-vid command),
             "opencv" (USB webcam / Mac), or "auto" = try them in that order.
    rotate:  0 or 180, for a camera mounted upside down.
    """

    def __init__(self, backend="auto", index=0, size=(640, 480), rotate=0, fps=10):
        self.rotate = rotate
        errors = []
        order = ["picamera2", "pipe", "rpicam", "opencv"] if backend == "auto" else [backend]
        for b in order:
            try:
                getattr(self, "_open_" + b)(index, size, fps)
                self.backend = b
                print(f"[camera] using {b}")
                return
            except Exception as e:  # noqa: BLE001
                errors.append(f"{b}: {e}")
        raise RuntimeError("No camera backend worked:\n  " + "\n  ".join(errors))

    def _open_picamera2(self, index, size, fps):
        from picamera2 import Picamera2
        self.cam = Picamera2()
        self.cam.configure(self.cam.create_preview_configuration(
            main={"size": size, "format": "RGB888"}))
        self.cam.start()

    def _open_rpicam(self, index, size, fps):
        import shutil
        import subprocess
        exe = shutil.which("rpicam-vid") or shutil.which("libcamera-vid")
        if exe is None:
            raise RuntimeError("rpicam-vid not found")
        self.proc = subprocess.Popen(
            [exe, "-n", "-t", "0", "--width", str(size[0]), "--height", str(size[1]),
             "--framerate", str(fps), "--codec", "mjpeg", "-o", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        self.buf = b""
        self._read_rpicam()  # fail now, not later, if the camera does not start

    def _open_pipe(self, index, size, fps):
        import subprocess
        py = "/usr/bin/python3"
        if not os.path.exists(py):
            raise RuntimeError("no system Python at /usr/bin/python3")
        self.log_path = "/tmp/cam_stream.log"
        self.proc = subprocess.Popen(
            [py, os.path.join(HERE, "cam_stream.py"), "--width", str(size[0]),
             "--height", str(size[1])],
            stdout=subprocess.PIPE, stderr=open(self.log_path, "w"), bufsize=0)
        self.buf = b""
        try:
            self._read_rpicam()
        except RuntimeError:
            tail = open(self.log_path).read()[-600:]
            raise RuntimeError(f"cam_stream.py failed; log tail:\n{tail}")

    def _open_opencv(self, index, size, fps):
        import cv2
        self.cv2 = cv2
        self.cam = cv2.VideoCapture(index)
        self.cam.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        self.cam.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        if not self.cam.isOpened():
            raise RuntimeError("could not open camera")

    def _read_rpicam(self):
        import io
        from PIL import Image
        while True:
            s = self.buf.find(b"\xff\xd8")
            e = self.buf.find(b"\xff\xd9", s + 2) if s >= 0 else -1
            if s >= 0 and e >= 0:
                jpg, self.buf = self.buf[s:e + 2], self.buf[e + 2:]
                return np.array(Image.open(io.BytesIO(jpg)).convert("RGB"))
            chunk = self.proc.stdout.read(65536)
            if not chunk:
                raise RuntimeError("camera stream stopped (camera busy or not detected?)")
            self.buf += chunk

    def read_rgb(self):
        if self.backend == "picamera2":
            # picamera2 "RGB888" is actually BGR byte order -> flip to RGB
            img = self.cam.capture_array()[:, :, ::-1]
        elif self.backend in ("rpicam", "pipe"):
            img = self._read_rpicam()
        else:
            ok, frame = self.cam.read()
            if not ok:
                raise RuntimeError("Camera read failed")
            img = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
        if self.rotate == 180:
            img = img[::-1, ::-1]
        return np.ascontiguousarray(img)

    def close(self):
        if self.backend == "picamera2":
            self.cam.stop()
        elif self.backend in ("rpicam", "pipe"):
            self.proc.terminate()
        else:
            self.cam.release()
