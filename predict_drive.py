import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix)
from src.modeling import categorize

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--input', required=True)
ap.add_argument('--output', default='hasil_prediksi.csv')
ap.add_argument('--rename', default='', help='nama_model=nama_kolom_anda, dipisah koma')
ap.add_argument('--label-kolom', default='')
ap.add_argument('--paksa', action='store_true', help='tetap jalan walau banyak fitur tidak ada')
ap.add_argument('--ringkas', action='store_true', help='cetak ringkasan saja (cocok untuk demo video)')
a = ap.parse_args()

art = joblib.load(a.model)
feats, model, tau1, tau2 = art['feats'], art['model'], art['tau1'], art['tau2']
df = pd.read_csv(a.input)

for pair in [r for r in a.rename.split(',') if r.strip()]:
    nama_model, kolom_anda = [t.strip() for t in pair.split('=')]
    df[nama_model] = df[kolom_anda]

ada = [f for f in feats if f in df.columns]
hilang = [f for f in feats if f not in df.columns]
if not a.ringkas:
    print('Model skenario %s memerlukan %d fitur: %s' % (art['skenario'], len(feats), feats))
    print('Ditemukan  :', ada)
    print('Tidak ada  :', hilang)
if len(hilang) > len(feats) / 2 and not a.paksa:
    raise SystemExit('Lebih dari separuh fitur tidak ada, prediksi tidak bisa dipercaya. '
                     'Pakai --rename, atau model skenario A (hanya 4 fitur), atau --paksa.')
for f in hilang:
    df[f] = np.nan          # nanti diisi median data latih oleh pipeline

X = df[feats].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
persen_kosong = X.isna().mean().mul(100).round(1)
if not a.ringkas:
    print('Persen kosong per fitur pada data baru:\n', persen_kosong.to_string())

p = model.predict_proba(X)[:, 1]
out = df.copy()
out['risiko_p'] = p
out['kesehatan_H'] = 1 - p
out['kategori'] = categorize(p, tau1, tau2)
out.to_csv(a.output, index=False)
print('\nSebaran kategori:\n', out['kategori'].value_counts().to_string())
print('Hasil disimpan di', a.output)

if a.label_kolom:
    yb = pd.to_numeric(df[a.label_kolom], errors='coerce').fillna(0).astype(int).values
    yhat = (p >= tau2).astype(int)
    tn, fp, fn, tp = confusion_matrix(yb, yhat, labels=[0, 1]).ravel()
    print('\nEvaluasi pada data baru (ambang tau2 = %.4f):' % tau2)
    print('precision=%.3f recall=%.3f F1=%.3f' % (
        precision_score(yb, yhat, zero_division=0), recall_score(yb, yhat, zero_division=0),
        f1_score(yb, yhat, zero_division=0)))
    if len(set(yb)) == 2:
        print('ROC-AUC=%.3f' % roc_auc_score(yb, p))
    print('TP=%d FP=%d FN=%d TN=%d' % (tp, fp, fn, tn))
