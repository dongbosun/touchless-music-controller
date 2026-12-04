"""Controlled comparisons for the final slides (run on the Mac, from pi_recognizer/):

    python experiments.py && python make_figs.py

Needs data/hagrid_features.csv (from extract_landmarks.py) and data/arducam_test/.
Writes results/final/experiments.json; make_figs.py turns it into results/final/*.png.

Same split as train.py (GroupShuffleSplit by user, seed 0). Every model is scored on
HaGRID held-out users AND on our 120 Arducam photos (keypoints extracted with the same
MediaPipe model; predictions match the Pi run 120/120).
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import os

import gesture_lib as gl

F = [f"f{i}" for i in range(63)]
df = pd.read_csv("data/hagrid_features.csv")
X, y = df[F].to_numpy(np.float32), df.label.to_numpy()
g = df.user_id.fillna("").astype(str).to_numpy()
tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(X, y, g))
if not os.path.exists("data/arducam_features.csv"):  # keypoints of our 120 test photos
    from PIL import Image
    lm, rows = gl.make_landmarker("image"), []
    for cls in sorted(os.listdir("data/arducam_test")):
        for fn in sorted(os.listdir(f"data/arducam_test/{cls}")):
            pts = gl.detect_landmarks(lm, np.array(Image.open(f"data/arducam_test/{cls}/{fn}").convert("RGB")))
            rows.append([cls, fn] + list(gl.normalize(pts) if pts is not None else np.full(63, np.nan)))
    pd.DataFrame(rows, columns=["label", "image"] + F).to_csv("data/arducam_features.csv", index=False)
ar = pd.read_csv("data/arducam_features.csv").dropna()
Xa, ya = ar[F].to_numpy(np.float32), ar.label.to_numpy()

out = {}


def score(name, predict, n_params=None, size_kb=None):
    t0 = time.perf_counter()
    for _ in range(300):
        predict(Xa[:1])
    ms = (time.perf_counter() - t0) / 300 * 1000
    ph, pa = predict(X[te]), predict(Xa)
    r = dict(hagrid=accuracy_score(y[te], ph), hagrid_f1=f1_score(y[te], ph, average="macro"),
             ours=accuracy_score(ya, pa),
             ours_1to5=accuracy_score(ya[ya != "none"], pa[ya != "none"]),
             ours_none=accuracy_score(ya[ya == "none"], pa[ya == "none"]),
             ms=ms, params=n_params, kb=size_kb)
    out[name] = r
    print(f"{name:32s} HaGRID {r['hagrid']:.3f}  ours {r['ours']:.3f}  (1-5 {r['ours_1to5']:.3f}, none {r['ours_none']:.2f})  {ms:.3f} ms  params {n_params}")
    return r


def mlp_params(clf):
    return int(sum(W.size + b.size for W, b in zip(clf.coefs_, clf.intercepts_)))


def fit_mlp(hidden=(128, 64), mirror=True, idx=None, seed=0):
    idx = tr if idx is None else idx
    Xt, yt = X[idx], y[idx]
    if mirror:
        Xt, yt = np.vstack([Xt, gl.mirror(Xt)]), np.concatenate([yt, yt])
    sc = StandardScaler().fit(Xt)
    clf = MLPClassifier(hidden_layer_sizes=hidden, alpha=1e-3, max_iter=300,
                        early_stopping=True, random_state=seed).fit(sc.transform(Xt), yt)
    return sc, clf


# 0. deployed model (the exact weights on the Pi) and the rule baseline
dep = gl.NumpyMLP()
score("Deployed MLP (on the Pi)", lambda A: dep.predict(A)[0], 16838, 69)
score("Finger-count rule (no training)", gl.rule_predict, 0, 0)

# 1. model size
for h in [(16,), (32,), (64, 32), (128, 64), (256, 128)]:
    sc, clf = fit_mlp(h)
    score(f"MLP {'-'.join(map(str, h))}", lambda A, sc=sc, clf=clf: clf.predict(sc.transform(A)),
          mlp_params(clf), round(mlp_params(clf) * 4 / 1024, 1))

# 2. mirrored-hand augmentation on/off
sc, clf = fit_mlp(mirror=False)
score("MLP 128-64, no mirroring", lambda A: clf.predict(sc.transform(A)), mlp_params(clf))

# 3. other classifiers on the same 63 features
Xt = np.vstack([X[tr], gl.mirror(X[tr])]); yt = np.concatenate([y[tr], y[tr]])
sc = StandardScaler().fit(Xt)
lr = LogisticRegression(max_iter=2000).fit(sc.transform(Xt), yt)
score("Logistic regression", lambda A: lr.predict(sc.transform(A)), int(lr.coef_.size + lr.intercept_.size))
knn = KNeighborsClassifier(5).fit(sc.transform(Xt), yt)
score("k-NN (k=5)", lambda A: knn.predict(sc.transform(A)), int(Xt.size))
rf = RandomForestClassifier(100, random_state=0, n_jobs=-1).fit(Xt, yt)
score("Random forest (100 trees)", lambda A: rf.predict(A), int(sum(t.tree_.node_count for t in rf.estimators_)))

# 4. how much training data is needed (fraction of training USERS)
rng = np.random.default_rng(0)
users = np.unique(g[tr])
curve = []
for frac in [0.05, 0.1, 0.25, 0.5, 1.0]:
    accs = []
    for s in range(3 if frac < 1 else 1):
        keep = set(rng.choice(users, max(1, int(len(users) * frac)), replace=False))
        idx = np.array([i for i in tr if g[i] in keep])
        sc_, clf_ = fit_mlp(idx=idx, seed=s)
        accs.append(accuracy_score(y[te], clf_.predict(sc_.transform(X[te]))))
    curve.append(dict(frac=frac, n=int(len(idx)), acc=float(np.mean(accs))))
    print("data", frac, len(idx), np.mean(accs))
out["_data_curve"] = curve

# 5. hybrid: trust the rule when it sees a closed hand, otherwise the MLP
def hybrid(A):
    p, r = dep.predict(A)[0], gl.rule_predict(A)
    return np.where(r == "none", "none", p)
score("Hybrid: rule says fist -> none, else MLP", hybrid, 16838, 69)

# 6. confidence of the deployed model's mistakes on our photos (live demo uses >= 0.7)
pa, ca = dep.predict(Xa)
wrong = pa != ya
out["_conf"] = dict(correct=ca[~wrong].tolist(), wrong=ca[wrong].tolist(),
                    wrong_below_07=int((ca[wrong] < 0.7).sum()), n_wrong=int(wrong.sum()),
                    correct_below_07=int((ca[~wrong] < 0.7).sum()), n_correct=int((~wrong).sum()))
print("conf:", {k: v for k, v in out["_conf"].items() if not isinstance(v, list)})

# 7. training curve of the deployed configuration
sc, clf = fit_mlp()
out["_curve"] = dict(loss=[float(v) for v in clf.loss_curve_],
                     val=[float(v) for v in clf.validation_scores_], n_iter=int(clf.n_iter_))
os.makedirs("results/final", exist_ok=True)
json.dump(out, open("results/final/experiments.json", "w"), indent=1, default=float)
