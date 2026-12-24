import argparse
import os
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.data_prep import SCENARIOS, RATIOS, load_data, split_indices, undersample
from src.modeling import (
    train_knn,
    train_nb,
    risk_score,
    choose_thresholds,
    categorize
)
from src.evaluation import metrics, plot_k_curves, plot_best, importance

warnings.filterwarnings('ignore')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--out-dir', default='hasil')
    ap.add_argument('--max-healthy', type=int, default=0)
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    df = load_data(a.data_dir, a.max_healthy, a.seed)
    y_all = df.label.values
    i_tr, i_val, i_te = split_indices(y_all, a.seed)

    rows, kcurves, best = [], {}, None
    for scen, feats in SCENARIOS.items():
        X = df[feats]
        Xtr, ytr = X.iloc[i_tr], y_all[i_tr]
        Xval, yval = X.iloc[i_val], y_all[i_val]
        Xte, yte = X.iloc[i_te], y_all[i_te]
        for ratio in RATIOS:
            Xb, yb = undersample(Xtr, ytr, ratio, a.seed)
            for name in ['KNN', 'NB']:
                if name == 'KNN':
                    model, params, curves = train_knn(Xb, yb, a.seed)
                    for w, c in curves.items():
                        kcurves[(scen, ratio, w)] = c
                else:
                    model, params = train_nb(Xb, yb), {}
                p_val = risk_score(model, Xval)
                tau1, tau2 = choose_thresholds(yval, p_val)
                p_te = risk_score(model, Xte)
                m = metrics(yte, p_te, tau2)
                val_auc = roc_auc_score(yval, p_val)
                rows.append(dict(skenario=scen, rasio='%d:1' % ratio, model=name,
                                 parameter=str(params), tau1=tau1, tau2=tau2,
                                 val_roc_auc=val_auc, **m))
                print('[%s %d:1 %s] F1=%.3f P=%.3f R=%.3f AUC=%.3f %s' % (
                    scen, ratio, name, m['f1'], m['precision'],
                    m['recall'], m['roc_auc'], params))
                if name == 'KNN' and (best is None or val_auc > best['val_auc']):
                    best = dict(
                        val_auc=val_auc,
                        model=model,
                        feats=feats,
                        tau1=tau1,
                        tau2=tau2,
                        p_te=p_te,
                        yte=yte,
                        Xte=Xte
                    )

    pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, 'hasil_metrik.csv'), index=False)
    plot_k_curves(kcurves, a.out_dir)
    plot_best(best['yte'], best['p_te'], best['tau2'], a.out_dir)

    # Membuat kategori risiko SSD menggunakan threshold validasi
    kategori = categorize(
    best['p_te'],
    best['tau1'],
    best['tau2']
)

    # Menyimpan hasil prediksi SSD
    hasil_prediksi = df.iloc[i_te][['disk_id', 'node_id']].copy()

    hasil_prediksi['label_aktual'] = best['yte']
    hasil_prediksi['skor_risiko'] = best['p_te']
    hasil_prediksi['kategori_risiko'] = kategori

    hasil_prediksi.to_csv(
    os.path.join(a.out_dir, 'prediksi_risiko.csv'),
    index=False
    )

    print('\n=== DISTRIBUSI KATEGORI RISIKO ===')
    print(hasil_prediksi['kategori_risiko'].value_counts())

    print('\nHasil prediksi tersimpan di prediksi_risiko.csv')

    Xs, ys = best['Xte'], best['yte']

    if len(Xs) > 20000:
        positive = np.flatnonzero(ys == 1)
        negative = np.flatnonzero(ys == 0)

        number_negative = min(
            len(negative),
            max(0, 20000 - len(positive))
        )

        sampled_negative = np.random.default_rng(a.seed).choice(
            negative,
            size=number_negative,
            replace=False
        )

        selected = np.concatenate([positive, sampled_negative])
        Xs = Xs.iloc[selected]
        ys = ys[selected]

    importance(best['model'], Xs, ys, best['feats'], a.out_dir, a.seed)
    print('Selesai. Hasil ada di folder', a.out_dir)
    
    importance(best['model'], Xs, ys, best['feats'], a.out_dir, a.seed)
    print('Selesai. Hasil ada di folder', a.out_dir)


if __name__ == '__main__':
    main()