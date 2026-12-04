"""One-slide visualization: one Arducam photo per gesture, with the MediaPipe
hand skeleton and our model's prediction drawn on it (runs on the Pi or Mac).

    python make_gallery.py --tag 1m            # -> results/gallery_1m.png

Picks the first photo of each class taken at --tag (use --pick 3 to take the
4th photo instead) and tiles one, two, three / four, five, none in a 3 x 2 grid.
"""
import argparse
import glob
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import gesture_lib as gl
from eval_testset import NO_HAND, annotate

TILE = (480, 360)


def font(size):
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def caption(tile, cls, pred, conf):
    d = ImageDraw.Draw(tile)
    d.rectangle([0, 0, TILE[0], 44], fill=(0, 0, 0))
    d.text((12, 8), f"true: {cls}", font=font(24), fill=(255, 255, 255))
    ok = pred == cls
    d.text((210, 8), f"pred: {pred} ({conf:.2f})", font=font(24),
           fill=(120, 255, 120) if ok else (255, 90, 90))
    return tile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/arducam_test")
    ap.add_argument("--tag", default="1m")
    ap.add_argument("--pick", type=int, default=0, help="which photo of each class to use")
    a = ap.parse_args()

    lm = gl.make_landmarker("image", min_conf=0.3)
    mlp = gl.NumpyMLP()
    tiles = []
    for cls in gl.CLASSES:
        files = sorted(glob.glob(os.path.join(a.root, cls, f"{cls}_{a.tag}_*.jpg")))
        if not files:
            print(f"no {cls} photos with tag {a.tag}; leaving the tile empty")
            tiles.append(Image.new("RGB", TILE, (40, 40, 40)))
            continue
        path = files[min(a.pick, len(files) - 1)]
        rgb = np.array(Image.open(path).convert("RGB"))
        pts = gl.detect_landmarks(lm, rgb)
        if pts is None:
            pred, conf = NO_HAND, 0.0
        else:
            (pred,), (conf,) = mlp.predict(gl.normalize(pts))
        print(f"{cls:6s} {os.path.basename(path)} -> {pred} ({conf:.2f})")
        tile = annotate(rgb, pts, cls, pred, float(conf), caption=False).resize(TILE)
        tiles.append(caption(tile, cls, pred, float(conf)))

    W, H = TILE
    grid = Image.new("RGB", (3 * W + 4 * 8, 2 * H + 3 * 8), (0, 0, 0))
    for k, t in enumerate(tiles):
        grid.paste(t, (8 + (k % 3) * (W + 8), 8 + (k // 3) * (H + 8)))
    os.makedirs("results", exist_ok=True)
    out = f"results/gallery_{a.tag}.png"
    grid.save(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
