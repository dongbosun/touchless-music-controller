"""Extract MediaPipe hand keypoints from HaGRID into a CSV of features (Mac).

    python extract_landmarks.py --root data/raw --out data/hagrid_features.csv

Each hand box in the HaGRID annotations is cropped (with padding) and run
through MediaPipe, so every sample is one hand with a known label.
"""
import argparse
import csv
import glob
import json
import os
import random
import time

import numpy as np
from PIL import Image

import gesture_lib as gl

IMG_EXT = (".jpg", ".jpeg", ".png")


def feature_header():
    return [f"f{i}" for i in range(gl.N_LANDMARKS * 3)]


def crop_box(img, box, pad=0.3):
    """HaGRID box = normalized [x, y, w, h] (top-left). Pad and make square."""
    W, H = img.size
    x, y, w, h = box
    cx, cy = (x + w / 2) * W, (y + h / 2) * H
    side = max(w * W, h * H) * (1 + 2 * pad)
    l, t = max(0, cx - side / 2), max(0, cy - side / 2)
    r, b = min(W, cx + side / 2), min(H, cy + side / 2)
    crop = img.crop((int(l), int(t), int(r), int(b)))
    # MediaPipe works better when small 384p crops are upscaled a bit
    if min(crop.size) < 192:
        s = 192 / min(crop.size)
        crop = crop.resize((int(crop.size[0] * s), int(crop.size[1] * s)))
    return crop


def run_hagrid(args):
    image_index = {}
    for p in glob.glob(os.path.join(args.root, "**", "*"), recursive=True):
        if p.lower().endswith(IMG_EXT):
            image_index[os.path.splitext(os.path.basename(p))[0]] = p
    # Read every annotation JSON: "no_gesture" hands also appear in the
    # files of gestures we do not use (e.g. call.json).
    ann_files = glob.glob(os.path.join(args.root, "**", "*.json"), recursive=True)
    print(f"{len(image_index)} images, {len(ann_files)} annotation files")
    if not ann_files:
        raise SystemExit("No HaGRID annotation JSONs found under --root")

    # Collect candidate hands: (image_path, box, hagrid_label, user_id)
    cands = {c: [] for c in gl.CLASSES}
    for af in ann_files:
        with open(af) as f:
            ann = json.load(f)
        if not isinstance(ann, dict):
            continue
        for img_id, a in ann.items():
            if not isinstance(a, dict):
                continue
            path = image_index.get(img_id)
            if path is None:
                continue
            for box, lab in zip(a.get("bboxes", []), a.get("labels", [])):
                cls = gl.HAGRID_TO_CLASS.get(lab)
                if cls:
                    cands[cls].append((path, box, lab, a.get("user_id", "")))

    random.seed(0)
    jobs = []
    for cls, items in cands.items():
        random.shuffle(items)
        jobs += [(cls, *it) for it in items[:args.max_per_class]]
        print(f"  {cls:6s}: {len(items)} hands available, using {min(len(items), args.max_per_class)}")

    lm = gl.make_landmarker("image", min_conf=0.3)
    t0, kept = time.time(), 0
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "source_label", "user_id", "image"] + feature_header())
        for i, (cls, path, box, lab, uid) in enumerate(jobs):
            img = Image.open(path).convert("RGB")
            pts = gl.detect_landmarks(lm, np.array(crop_box(img, box)))
            if pts is not None:
                w.writerow([cls, lab, uid, os.path.basename(path)] + list(gl.normalize(pts)))
                kept += 1
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(jobs)} done, {kept} hands found, "
                      f"{(i + 1) / (time.time() - t0):.1f} img/s")
    print(f"Saved {kept}/{len(jobs)} samples to {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-per-class", type=int, default=1500)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    run_hagrid(a)
