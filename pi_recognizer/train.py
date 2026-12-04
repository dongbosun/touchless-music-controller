"""Train our gesture classifier on HaGRID keypoints (run on the Mac).

    python train.py --features data/hagrid_features.csv

Outputs
  models/gesture_mlp.npz            weights for the Pi (numpy only, under 100 KB)
  results/metrics.json              accuracy of MLP vs. finger-counting rule
  results/cm_hagrid_mlp.png         confusion matrix, HaGRID held-out users
  results/cm_hagrid_rule.png        same, for the rule-based baseline

The split is by user_id, so test users never appear in training.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import gesture_lib as gl
from plotting import plot_confusion


def load(path):
    df = pd.read_csv(path)
    feats = df[[f"f{i}" for i in range(63)]].to_numpy(np.float32)
    return df, feats


def export_npz(path, scaler, clf):
    arrays = {"mean": scaler.mean_.astype(np.float32),
              "scale": scaler.scale_.astype(np.float32),
              "classes": np.array(clf.classes_, dtype=str),
              "n_layers": np.array(len(clf.coefs_))}
    for i, (W, b) in enumerate(zip(clf.coefs_, clf.intercepts_)):
        arrays[f"W{i}"] = W.astype(np.float32)
        arrays[f"b{i}"] = b.astype(np.float32)
    np.savez(path, **arrays)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/hagrid_features.csv")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--hidden", default="128,64")
    a = ap.parse_args()
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    df, X = load(a.features)
    y = df["label"].to_numpy()
    groups = df["user_id"].fillna("").astype(str).to_numpy()
    if (groups == "").all():  # no user ids -> plain random split
        groups = np.arange(len(df)).astype(str)
    print("Samples per class:\n" + df["label"].value_counts().to_string())

    tr, te = next(GroupShuffleSplit(1, test_size=a.test_frac, random_state=0)
                  .split(X, y, groups))
    # Augment training set with mirrored hands so left and right both work
    Xtr = np.vstack([X[tr], gl.mirror(X[tr])])
    ytr = np.concatenate([y[tr], y[tr]])

    scaler = StandardScaler().fit(Xtr)
    hidden = tuple(int(h) for h in a.hidden.split(","))
    clf = MLPClassifier(hidden_layer_sizes=hidden, alpha=1e-3, max_iter=300,
                        early_stopping=True, random_state=0)
    t0 = time.time()
    clf.fit(scaler.transform(Xtr), ytr)
    train_s = time.time() - t0
    export_npz(gl.MLP_PATH, scaler, clf)

    # Evaluate with the exported numpy model (exactly what runs on the Pi)
    mlp = gl.NumpyMLP(gl.MLP_PATH)
    pred_mlp, _ = mlp.predict(X[te])
    pred_rule = gl.rule_predict(X[te])
    t0 = time.time()
    for _ in range(1000):
        mlp.predict(X[te][:1])
    infer_ms = (time.time() - t0)  # 1000 runs -> seconds == ms per run

    labels = [c for c in gl.CLASSES if c in set(y)]
    acc_mlp = accuracy_score(y[te], pred_mlp)
    acc_rule = accuracy_score(y[te], pred_rule)
    print(f"\nTrained in {train_s:.1f} s; MLP inference {infer_ms:.3f} ms/sample")
    print(f"Held-out users: {len(te)} samples")
    print(f"  MLP accuracy : {acc_mlp:.3f}")
    print(f"  Rule accuracy: {acc_rule:.3f}\n")
    print(classification_report(y[te], pred_mlp, labels=labels, digits=3))

    plot_confusion(y[te], pred_mlp, labels, "results/cm_hagrid_mlp.png",
                   f"Our MLP on HaGRID held-out users (acc {acc_mlp:.1%})")
    plot_confusion(y[te], pred_rule, labels, "results/cm_hagrid_rule.png",
                   f"Finger-count rule on HaGRID held-out users (acc {acc_rule:.1%})")
    with open("results/metrics.json", "w") as f:
        json.dump({"n_train": int(len(tr)), "n_test": int(len(te)),
                   "acc_mlp": acc_mlp, "acc_rule": acc_rule,
                   "train_seconds": train_s, "mlp_infer_ms": infer_ms,
                   "hidden": hidden,
                   "report": classification_report(y[te], pred_mlp, labels=labels,
                                                   output_dict=True)},
                  f, indent=2)
    print("Saved models/gesture_mlp.npz and results/")


if __name__ == "__main__":
    main()
