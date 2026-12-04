"""Figures for the slides: raw image vs. extracted stick figure (21 keypoints).

    python visualize.py hagrid   # -> results/vis_hagrid.png   (training data)
    python visualize.py ours     # -> results/vis_ours_1m.png  (our Arducam photos)

Each figure is 2 rows x 6 gestures (one, two, three, four, five, none):
top row = raw hand crop, bottom row = the normalized keypoints the MLP sees.
For our photos the bottom row also shows the model's prediction.
"""
import argparse
import csv
import glob
import json
import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import gesture_lib as gl

BG, CARD, ACC, WHITE, GRAY, RED = (0, 0, 0), (50, 50, 50), (222, 255, 154), (255, 255, 255), (170, 170, 170), (255, 110, 110)
FINGERS = {  # landmark chains per finger, with a colour each
    "thumb": ([0, 1, 2, 3, 4], (255, 160, 110)),
    "index": ([0, 5, 6, 7, 8], (222, 255, 154)),
    "middle": ([9, 10, 11, 12], (128, 222, 234)),
    "ring": ([13, 14, 15, 16], (179, 157, 219)),
    "pinky": ([0, 17, 18, 19, 20], (244, 143, 177)),
}
PALM = [5, 9, 13, 17]
T = 300  # tile size in px
LABEL_H = 40


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def stick(feat, caption=None, cap_color=WHITE):
    """Draw normalized keypoints (wrist at origin, palm size 1) on a dark tile."""
    img = Image.new("RGB", (T, T), CARD)
    d = ImageDraw.Draw(img)
    p = np.asarray(feat).reshape(21, 3)[:, :2]
    lo, hi = p.min(0), p.max(0)
    s = 0.78 * T / max(hi - lo)
    c = (lo + hi) / 2
    xy = (p - c) * s + T / 2
    pts = [tuple(v) for v in xy]
    for a, b in zip(PALM, PALM[1:]):
        d.line([pts[a], pts[b]], fill=GRAY, width=4)
    for chain, col in FINGERS.values():
        d.line([pts[i] for i in chain], fill=col, width=6, joint="curve")
    for x, y in pts:
        d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=WHITE)
    if caption:
        d.text((10, T - 34), caption, font=font(22), fill=cap_color)
    return img


def square_crop(img, cx, cy, side):
    W, H = img.size
    side = max(side, 64)
    box = (int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))
    canvas = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), (30, 30, 30))
    canvas.paste(img.crop((max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3]))),
                 (max(0, -box[0]), max(0, -box[1])))
    return canvas.resize((T, T))


def box_only(img, x0, y0, x1, y1):
    """Crop exactly to the hand box and letterbox it on black (no background)."""
    W, H = img.size
    c = img.crop((max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))))
    s = (T - 8) / max(c.size)
    c = c.resize((max(1, int(c.width * s)), max(1, int(c.height * s))))
    tile = Image.new("RGB", (T, T), BG)
    tile.paste(c, ((T - c.width) // 2, (T - c.height) // 2))
    return tile


def grid(title, tiles_top, tiles_bottom, row_names, out):
    n = len(tiles_top)
    gap, left = 12, 150
    W = left + n * (T + gap)
    H = 70 + LABEL_H + 2 * (T + gap)
    g = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(g)
    d.text((16, 18), title, font=font(30), fill=WHITE)
    for k, name in enumerate(gl.CLASSES):
        d.text((left + k * (T + gap) + 10, 70), name, font=font(26), fill=ACC)
    for r, (tiles, rname) in enumerate(zip([tiles_top, tiles_bottom], row_names)):
        y = 70 + LABEL_H + r * (T + gap)
        d.text((16, y + T // 2 - 30), rname, font=font(22), fill=GRAY)
        for k, t in enumerate(tiles):
            g.paste(t, (left + k * (T + gap), y))
    os.makedirs("results", exist_ok=True)
    g.save(out)
    print("wrote", out)


def hagrid(args):
    rows = list(csv.DictReader(open(args.features)))
    random.seed(args.seed)
    pool = {}  # a few hundred candidates per class
    for cls in gl.CLASSES:
        cand = [r for r in rows if r["label"] == cls]
        random.shuffle(cand)
        pool[cls] = cand[:300]
    want = {r["image"].rsplit(".", 1)[0]: r for c in pool.values() for r in c}
    boxes = {}
    for af in glob.glob(os.path.join(args.root, "**", "*.json"), recursive=True):
        ann = json.load(open(af))
        if not isinstance(ann, dict):
            continue
        for stem, r in want.items():
            a = ann.get(stem)
            if isinstance(a, dict) and stem not in boxes:
                for box, lab in zip(a.get("bboxes", []), a.get("labels", [])):
                    if lab == r["source_label"]:
                        boxes[stem] = box
    # close-up hands (largest box) keep faces and bystanders out of the crop
    picks = {}
    for cls, cand in pool.items():
        cand = [r for r in cand if r["image"].rsplit(".", 1)[0] in boxes]
        picks[cls] = max(cand, key=lambda r: boxes[r["image"].rsplit(".", 1)[0]][2]
                         * boxes[r["image"].rsplit(".", 1)[0]][3])
    need = {r["image"].rsplit(".", 1)[0] for r in picks.values()}
    paths = {}
    for p in glob.glob(os.path.join(args.root, "**", "*.jpg"), recursive=True):
        stem = os.path.basename(p).rsplit(".", 1)[0]
        if stem in need:
            paths[stem] = p
    top, bottom = [], []
    for cls in gl.CLASSES:
        r = picks[cls]
        stem = r["image"].rsplit(".", 1)[0]
        img = Image.open(paths[stem]).convert("RGB")
        x, y, w, h = boxes[stem]
        W, H = img.size
        top.append(box_only(img, x * W, y * H, (x + w) * W, (y + h) * H))
        feat = [float(r[f"f{i}"]) for i in range(63)]
        bottom.append(stick(feat, caption=f"HaGRID: {r['source_label']}", cap_color=GRAY))
    grid("Training data (HaGRID): image -> 21 keypoints", top, bottom,
         ["raw image", "keypoints"], "results/vis_hagrid.png")


def ours(args):
    lm = gl.make_landmarker("image", min_conf=0.3)
    mlp = gl.NumpyMLP()
    top, bottom = [], []
    for cls in gl.CLASSES:
        files = sorted(glob.glob(os.path.join(args.photos, cls, f"{cls}_{args.tag}_*.jpg")))
        path = files[min(args.pick, len(files) - 1)]
        img = Image.open(path).convert("RGB")
        rgb = np.array(img)
        pts = gl.detect_landmarks(lm, rgb)
        if pts is None:
            top.append(img.resize((T, T)))
            blank = Image.new("RGB", (T, T), CARD)
            ImageDraw.Draw(blank).text((10, T - 34), "no hand found", font=font(22), fill=RED)
            bottom.append(blank)
            continue
        lo, hi = pts[:, :2].min(0), pts[:, :2].max(0)
        cx, cy = (lo + hi) / 2
        top.append(square_crop(img, cx, cy, max(hi - lo) * 1.6))
        f = gl.normalize(pts)
        (pred,), (conf,) = mlp.predict(f)
        bottom.append(stick(f, caption=f"pred: {pred} ({conf:.2f})",
                            cap_color=ACC if pred == cls else RED))
        print(f"{cls:6s} {os.path.basename(path)} -> {pred} ({conf:.2f})")
    grid(f"Our Arducam photos at {args.tag}: image -> 21 keypoints -> prediction", top, bottom,
         ["raw photo", "keypoints"], f"results/vis_ours_{args.tag}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["hagrid", "ours"])
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--features", default="data/hagrid_features.csv")
    ap.add_argument("--photos", default="data/arducam_test")
    ap.add_argument("--tag", default="1m")
    ap.add_argument("--pick", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    hagrid(a) if a.which == "hagrid" else ours(a)
