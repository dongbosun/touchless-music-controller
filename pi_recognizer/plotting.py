"""Confusion matrix helpers (numpy + optional matplotlib; no scikit-learn,
so they also run on the Raspberry Pi)."""
import numpy as np


def confusion(y_true, y_pred, row_labels, col_labels):
    idx_r = {c: i for i, c in enumerate(row_labels)}
    idx_c = {c: i for i, c in enumerate(col_labels)}
    cm = np.zeros((len(row_labels), len(col_labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in idx_r and p in idx_c:
            cm[idx_r[t], idx_c[p]] += 1
    return cm


def print_confusion(cm, row_labels, col_labels):
    w = max(6, max(len(c) for c in col_labels) + 1)
    print("true\\pred".ljust(10) + "".join(c.rjust(w) for c in col_labels))
    for r, row in zip(row_labels, cm):
        print(r.ljust(10) + "".join(str(v).rjust(w) for v in row))


def plot_confusion(y_true, y_pred, labels, path, title, extra_pred_labels=()):
    """Row-normalized confusion matrix with counts in each cell.
    extra_pred_labels: prediction-only columns such as 'no hand'."""
    cols = list(labels) + list(extra_pred_labels)
    cm = confusion(y_true, y_pred, labels, cols)
    print_confusion(cm, labels, cols)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed; skipped the PNG)")
        return cm
    rows = cm.sum(1, keepdims=True)
    norm = np.divide(cm, rows, out=np.zeros_like(cm, dtype=float), where=rows > 0)
    fig, ax = plt.subplots(figsize=(1.1 * len(cols) + 2, 1.0 * len(labels) + 1.6))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(cols)):
            if cm[i, j]:
                ax.text(j, i, f"{norm[i, j]:.0%}\n({cm[i, j]})", ha="center",
                        va="center", fontsize=9,
                        color="white" if norm[i, j] > 0.55 else "#222")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True gesture")
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"  wrote {path}")
    return cm
