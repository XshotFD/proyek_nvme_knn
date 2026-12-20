import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    ConfusionMatrixDisplay,
)
from sklearn.inspection import permutation_importance


def metrics(y, p, tau2):
    """Hitung metrik evaluasi berdasarkan ambang risiko tau2."""
    y = np.asarray(y)
    p = np.asarray(p)
    yhat = (p >= tau2).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, yhat, labels=[0, 1]
    ).ravel()

    # ROC-AUC tidak dapat dihitung jika data hanya memiliki satu kelas.
    try:
        auc = roc_auc_score(y, p)
    except ValueError:
        auc = float("nan")

    return {
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
        "roc_auc": auc,
        "pr_auc": average_precision_score(y, p),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def plot_k_curves(kcurves, out_dir):
    """Simpan grafik pengaruh K untuk pembobotan uniform dan distance."""
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)

    for ax, weight in zip(axes, ["uniform", "distance"]):
        for (scenario, ratio, current_weight), (ks, scores) in kcurves.items():
            if current_weight == weight:
                ax.plot(
                    ks,
                    scores,
                    marker="o",
                    label=f"Skenario {scenario}, {ratio}:1",
                )

        ax.set_title("Pembobotan: " + weight)
        ax.set_xlabel("Nilai K")
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("ROC-AUC (validasi silang)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "pengaruh_K.png"), dpi=200)
    plt.close(fig)


def plot_best(y, p, tau2, out_dir):
    """Simpan kurva ROC dan matriks konfusi konfigurasi KNN terbaik."""
    os.makedirs(out_dir, exist_ok=True)
    y = np.asarray(y)
    p = np.asarray(p)

    fpr, tpr, _ = roc_curve(y, p)
    auc = roc_auc_score(y, p)

    plt.figure(figsize=(4, 3.6))
    plt.plot(fpr, tpr, label=f"KNN (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "roc_terbaik.png"), dpi=200)
    plt.close()

    cm = confusion_matrix(y, (p >= tau2).astype(int), labels=[0, 1])
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Sehat", "Gagal"],
    )
    disp.plot(cmap="Blues", colorbar=False)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "matriks_konfusi.png"), dpi=200)
    plt.close()


def importance(model, X, y, feats, out_dir, seed=42):
    """Hitung permutation importance dan simpan hasilnya sebagai CSV."""
    os.makedirs(out_dir, exist_ok=True)

    pi = permutation_importance(
        model,
        X,
        y,
        scoring="roc_auc",
        n_repeats=5,
        random_state=seed,
        n_jobs=-1,
    )

    imp = pd.DataFrame(
        {
            "fitur": feats,
            "penurunan_roc_auc": pi.importances_mean,
        }
    )
    imp = imp.sort_values(
        "penurunan_roc_auc", ascending=False
    )
    imp.to_csv(
        os.path.join(out_dir, "permutation_importance.csv"),
        index=False,
    )
    return imp
