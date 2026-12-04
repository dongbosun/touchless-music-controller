"""Figures for the final slides, from results/final/experiments.json (run after experiments.py)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import gesture_lib as gl
from plotting import plot_confusion

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9e9e9e"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
E = json.load(open("results/final/experiments.json"))
OUT = "results/final"


def clean(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# 1. training curve: two panels, one y-scale each
c = E["_curve"]
ep = np.arange(1, c["n_iter"] + 1)
best = int(np.argmax(c["val"])) + 1
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
a1.plot(ep, c["loss"], color=BLUE, lw=2)
a1.set(xlabel="Epoch", ylabel="Training loss (cross-entropy)")
a1.set_title("Training loss", loc="left", color=INK, fontsize=13)
a2.plot(ep, np.array(c["val"]) * 100, color=BLUE, lw=2)
a2.axvline(best, color=GREY, ls="--", lw=1)
a2.annotate(f"best: epoch {best}\n{max(c['val']):.1%}", (best, max(c["val"]) * 100),
            xytext=(best + 1.2, max(c["val"]) * 100 - 4), color=INK2, fontsize=11)
a2.set(xlabel="Epoch", ylabel="Validation accuracy (%)")
a2.set_title("Validation accuracy (10% of training set)", loc="left", color=INK, fontsize=13)
for a in (a1, a2):
    clean(a)
fig.tight_layout()
fig.savefig(f"{OUT}/training_curve.png", dpi=200)

# 2. method comparison, HaGRID vs our photos
rows = [("Our MLP (deployed)", "Deployed MLP (on the Pi)"),
        ("MLP + rule hybrid", "Hybrid: rule says fist -> none, else MLP"),
        ("Finger-count rule", "Finger-count rule (no training)"),
        ("Logistic regression", "Logistic regression"),
        ("k-NN (k=5)", "k-NN (k=5)"),
        ("Random forest", "Random forest (100 trees)")]
names = [r[0] for r in rows][::-1]
hg = [E[r[1]]["hagrid"] * 100 for r in rows][::-1]
ou = [E[r[1]]["ours"] * 100 for r in rows][::-1]
yv = np.arange(len(names))
fig, ax = plt.subplots(figsize=(10, 4.6))
ax.barh(yv + 0.2, hg, 0.38, color=BLUE, label="HaGRID held-out users (1,482 hands)")
ax.barh(yv - 0.2, ou, 0.38, color=ORANGE, label="Our Arducam photos on the Pi (120)")
for i in range(len(names)):
    ax.text(hg[i] + 0.4, yv[i] + 0.2, f"{hg[i]:.1f}%", va="center", fontsize=10.5, color=INK)
    ax.text(ou[i] + 0.4, yv[i] - 0.2, f"{ou[i]:.1f}%", va="center", fontsize=10.5, color=INK)
ax.set_yticks(yv, names)
ax.set_xlim(50, 102)
ax.set_xlabel("Accuracy (%)")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False, fontsize=10.5)
fig.tight_layout()
fig.savefig(f"{OUT}/model_compare.png", dpi=200)

# 3. how much data: accuracy vs number of training hands
d = E["_data_curve"]
n = [r["n"] for r in d]
acc = [r["acc"] * 100 for r in d]
fig, ax = plt.subplots(figsize=(6.2, 4.0))
ax.plot(n, acc, color=BLUE, lw=2, marker="o", ms=8)
for x, v in zip(n, acc):
    ax.annotate(f"{v:.1f}%", (x, v), xytext=(0, 9), textcoords="offset points",
                ha="center", fontsize=10.5, color=INK)
ax.set_xscale("log")
ax.set_xticks(n, [f"{x:,}" for x in n])
ax.minorticks_off()
ax.set_ylim(90, 98)
ax.set(xlabel="Training hands (log scale)", ylabel="HaGRID held-out accuracy (%)")
clean(ax)
fig.tight_layout()
fig.savefig(f"{OUT}/data_curve.png", dpi=200)

# 4. confidence of right vs wrong predictions on our photos (deployed MLP)
cf = E["_conf"]
fig, ax = plt.subplots(figsize=(6.2, 4.0))
bins = np.linspace(0.2, 1.0, 17)
ax.hist([cf["correct"], cf["wrong"]], bins=bins, color=[BLUE, ORANGE], rwidth=0.9,
        label=[f"correct ({cf['n_correct']})", f"wrong ({cf['n_wrong']})"])
ax.axvline(0.7, color=INK2, ls="--", lw=1.2)
ax.text(0.69, ax.get_ylim()[1] * 0.92, "live threshold 0.7\n(below: no action)", ha="right",
        fontsize=10.5, color=INK2)
ax.set(xlabel="MLP confidence (top softmax probability)", ylabel="Photos")
ax.legend(frameon=False, loc="upper left", fontsize=10.5)
clean(ax)
fig.tight_layout()
fig.savefig(f"{OUT}/confidence.png", dpi=200)

# 5. confusion matrix of the hybrid on our photos
ar = pd.read_csv("data/arducam_features.csv")
X = ar[[f"f{i}" for i in range(63)]].to_numpy(np.float32)
p, _ = gl.hybrid_predict(gl.NumpyMLP(), X)
labels = [c for c in gl.CLASSES if c in set(ar.label)]
plot_confusion(ar.label.to_numpy(), p, labels, f"{OUT}/cm_arducam_hybrid.png",
               f"MLP + rule hybrid on our Arducam photos (acc {np.mean(p == ar.label):.1%})")
print("best epoch", best, "of", c["n_iter"])
