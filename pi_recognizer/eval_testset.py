"""Evaluate our model on the Arducam test photos (runs on the Pi or the Mac).

    python eval_testset.py --root data/arducam_test

For every photo: MediaPipe keypoints -> our MLP (numpy). Reports accuracy,
the confusion matrix (with a 'no hand' column for photos where MediaPipe
missed the hand), accuracy per tag (distance sweep) and per-frame latency.

Outputs results/cm_arducam_mlp.png, results/cm_arducam_rule.png,
results/arducam_predictions.csv, results/arducam_metrics.json
With --vis, also results/vis/<class>/<photo>.jpg with the detected hand
skeleton and "true -> pred" drawn on each photo.
"""
import argparse
import csv
import json
import os
import platform
import time
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw

import gesture_lib as gl
from plotting import plot_confusion

NO_HAND = "no_hand"
# MediaPipe hand skeleton (pairs of landmark indices)
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
         (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
         (18, 19), (19, 20), (0, 17)]


def annotate(rgb, pts, label, pred, conf, caption=True):
    """Return the photo with the detected skeleton and 'true -> pred' drawn on it."""
    img = Image.fromarray(rgb)
    d = ImageDraw.Draw(img)
    lw = max(2, img.width // 200)
    if pts is not None:
        for a, b in BONES:
            d.line([tuple(pts[a, :2]), tuple(pts[b, :2])], fill=(0, 255, 0), width=lw)
        for x, y, _ in pts:
            d.ellipse([x - 2 * lw, y - 2 * lw, x + 2 * lw, y + 2 * lw], fill=(255, 0, 0))
    if not caption:
        return img
    txt = f"true {label} -> pred {pred} ({conf:.2f})"
    d.rectangle([0, 0, 12 + 7 * len(txt), 26], fill=(0, 0, 0))
    d.text((6, 6), txt, fill=(0, 255, 0) if pred == label else (255, 80, 80))
    return img


def save_vis(rgb, pts, label, pred, conf, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    annotate(rgb, pts, label, pred, conf).save(path, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/arducam_test")
    ap.add_argument("--vis", action="store_true",
                    help="also save annotated photos to results/vis/<class>/")
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)

    lm = gl.make_landmarker("image", min_conf=0.3)
    mlp = gl.NumpyMLP()
    rows, t_mp, t_mlp = [], [], []
    for cls in gl.CLASSES:
        d = os.path.join(a.root, cls)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            parts = os.path.splitext(fn)[0].split("_")
            tag = parts[1] if len(parts) >= 3 else ""
            rgb = np.array(Image.open(os.path.join(d, fn)).convert("RGB"))
            t0 = time.perf_counter()
            pts = gl.detect_landmarks(lm, rgb)
            t1 = time.perf_counter()
            if pts is None:
                p_mlp = p_rule = NO_HAND
                conf = 0.0
            else:
                f = gl.normalize(pts)
                (p_mlp,), (conf,) = mlp.predict(f)
                t2 = time.perf_counter()
                t_mlp.append((t2 - t1) * 1000)
                p_rule = gl.rule_predict(f)[0]
            t_mp.append((t1 - t0) * 1000)
            if a.vis:
                save_vis(rgb, pts, cls, p_mlp, float(conf), os.path.join("results", "vis", cls, fn))
            rows.append({"image": fn, "label": cls, "tag": tag, "pred_mlp": p_mlp,
                         "conf": round(float(conf), 3), "pred_rule": p_rule})
    if not rows:
        raise SystemExit(f"No images under {a.root}/<class>/")

    with open("results/arducam_predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    y = [r["label"] for r in rows]
    labels = [c for c in gl.CLASSES if c in set(y)]
    acc = lambda key, rs: float(np.mean([r[key] == r["label"] for r in rs]))
    detected = [r for r in rows if r["pred_mlp"] != NO_HAND]
    by_tag = defaultdict(list)
    for r in rows:
        by_tag[r["tag"]].append(r)

    m = {
        "device": platform.machine(),
        "n_images": len(rows),
        "hand_detect_rate": len(detected) / len(rows),
        "acc_mlp_all": acc("pred_mlp", rows),
        "acc_mlp_detected": acc("pred_mlp", detected) if detected else None,
        "acc_rule_all": acc("pred_rule", rows),
        "acc_mlp_by_tag": {t: acc("pred_mlp", rs) for t, rs in sorted(by_tag.items())},
        "mediapipe_ms_median": float(np.median(t_mp)),
        "mlp_ms_median": float(np.median(t_mlp)) if t_mlp else None,
    }
    print(json.dumps(m, indent=2))
    print("\nMLP:")
    plot_confusion(y, [r["pred_mlp"] for r in rows], labels, "results/cm_arducam_mlp.png",
                   f"Our MLP on Arducam test set (acc {m['acc_mlp_all']:.1%})", [NO_HAND])
    print("\nFinger-count rule:")
    plot_confusion(y, [r["pred_rule"] for r in rows], labels, "results/cm_arducam_rule.png",
                   f"Finger-count rule on Arducam test set (acc {m['acc_rule_all']:.1%})",
                   [NO_HAND])
    with open("results/arducam_metrics.json", "w") as f:
        json.dump(m, f, indent=2)


if __name__ == "__main__":
    main()
