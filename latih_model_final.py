"""Melatih konfigurasi terbaik SAJA (tanpa pencarian K) lalu menyimpannya agar bisa dipakai lagi.

Contoh (konfigurasi terbaik laporan: skenario B, rasio 5:1, K=25, pembobotan jarak):
    python latih_model_final.py --data-dir data

Keluaran:
    model/knn_B_5.joblib             model + daftar fitur + ambang tau1/tau2
    hasil_final/kategori_kesehatan.csv   sebaran Sehat/Waspada/Berisiko pada data uji
Pembagian data, undersampling, dan seed sama dengan nvme_health_knn.py,
sehingga metrik data uji harus sama dengan baris konfigurasi terbaik di hasil_metrik.csv.
"""
import argparse
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from src.data_prep import SCENARIOS, load_data, split_indices, undersample, make_pipeline
from src.modeling import risk_score, choose_thresholds, categorize
from src.evaluation import metrics

ap = argparse.ArgumentParser()
ap.add_argument('--data-dir', required=True)
ap.add_argument('--skenario', default='B', choices=['A', 'B'])
ap.add_argument('--rasio', type=int, default=5)
ap.add_argument('--k', type=int, default=25)
ap.add_argument('--bobot', default='distance', choices=['uniform', 'distance'])
ap.add_argument('--max-healthy', type=int, default=0)
ap.add_argument('--seed', type=int, default=42)
a = ap.parse_args()

df = load_data(a.data_dir, a.max_healthy, a.seed)
y = df.label.values
i_tr, i_val, i_te = split_indices(y, a.seed)
feats = SCENARIOS[a.skenario]
X = df[feats]

Xb, yb = undersample(X.iloc[i_tr], y[i_tr], a.rasio, a.seed)
model = make_pipeline(KNeighborsClassifier(n_neighbors=a.k, weights=a.bobot)).fit(Xb, yb)

p_val = risk_score(model, X.iloc[i_val])
tau1, tau2 = choose_thresholds(y[i_val], p_val)
p_te = risk_score(model, X.iloc[i_te])
m = metrics(y[i_te], p_te, tau2)
print('tau1 = %.4f, tau2 = %.4f' % (tau1, tau2))
print('Data uji: precision=%.3f recall=%.3f F1=%.3f ROC-AUC=%.3f' % (
    m['precision'], m['recall'], m['f1'], m['roc_auc']))
print('TP=%d FP=%d FN=%d TN=%d' % (m['tp'], m['fp'], m['fn'], m['tn']))

os.makedirs('model', exist_ok=True)
path = 'model/knn_%s_%d.joblib' % (a.skenario, a.rasio)
joblib.dump(dict(model=model, feats=feats, tau1=tau1, tau2=tau2, skenario=a.skenario,
                 rasio=a.rasio, k=a.k, bobot=a.bobot), path)
print('Model disimpan di', path)

os.makedirs('hasil_final', exist_ok=True)
kat = categorize(p_te, tau1, tau2)
tab = pd.crosstab(pd.Series(kat, name='kategori'), pd.Series(np.where(y[i_te] == 1, 'gagal', 'sehat'), name='status_asli'))
tab = tab.reindex(['Sehat', 'Waspada', 'Berisiko']).fillna(0).astype(int)
tab.to_csv('hasil_final/kategori_kesehatan.csv')
print(tab)
