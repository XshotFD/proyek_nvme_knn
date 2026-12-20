import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix, roc_curve,
                             ConfusionMatrixDisplay)
from sklearn.inspection import permutation_importance


def metrics(y, p, tau2):
    yhat = (p >= tau2).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return dict(precision=precision_score(y, yhat, zero_division=0),
                recall=recall_score(y, yhat, zero_division=0),
                f1=f1_score(y, yhat, zero_division=0),
                roc_auc=roc_auc_score(y, p),
                pr_auc=average_precision_score(y, p),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def plot_k_curves(kcurves, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, w in zip(axes, ['uniform', 'distance']):
        for (scen, ratio, ww), (ks, sc) in kcurves.items():
            if ww == w:
                ax.plot(ks, sc, marker='o', label='Skenario %s, %d:1' % (scen, ratio))
        ax.set_title('Pembobotan: ' + w)
        ax.set_xlabel('Nilai K')
        ax.grid(alpha=.3)
    axes[0].set_ylabel('ROC-AUC (validasi silang)')
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'pengaruh_K.png'), dpi=200)
    plt.close(fig)


def plot_best(y, p, tau2, out_dir):
    fpr, tpr, _ = roc_curve(y, p)
    plt.figure(figsize=(4, 3.6))
    plt.plot(fpr, tpr, label='KNN (AUC=%.3f)' % roc_auc_score(y, p))
    plt.plot([0, 1], [0, 1], '--', color='gray')
    plt.xlabel('False positive rate')
    plt.ylabel('True positive rate')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'roc_terbaik.png'), dpi=200)
    plt.close()
    cm = confusion_matrix(y, (p >= tau2).astype(int))
    ConfusionMatrixDisplay(cm, display_labels=['Sehat', 'Gagal']).plot(cmap='Blues', colorbar=False)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'matriks_konfusi.png'), dpi=200)
    plt.close()


def importance(model, X, y, feats, out_dir, seed=42):
    pi = permutation_importance(model, X, y, scoring='roc_auc',
                                n_repeats=5, random_state=seed, n_jobs=-1)
    imp = pd.DataFrame({'fitur': feats, 'penurunan_roc_auc': pi.importances_mean})
    imp.sort_values('penurunan_roc_auc').to_csv(
        os.path.join(out_dir, 'permutation_importance.csv'), index=False)