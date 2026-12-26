"""Menampilkan contoh drive dari hasil demo (jalankan setelah predict_drive.py).

    python tampilkan_contoh.py                       # memakai split/demo_prediksi.csv
    python tampilkan_contoh.py --input split/demo_prediksi.csv
"""
import argparse
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--input', default='split/demo_prediksi.csv')
a = ap.parse_args()

d = pd.read_csv(a.input)
kol = [c for c in ['disk_id', 'S1', 'S5', 'S4', 'WAF', 'label', 'risiko_p', 'kesehatan_H', 'kategori'] if c in d.columns]
print('--- 5 drive dengan risiko tertinggi ---')
print(d.sort_values('risiko_p', ascending=False)[kol].head(5).round(3).to_string(index=False))
print()
print('--- 3 drive paling sehat ---')
print(d.sort_values('risiko_p')[kol].head(3).round(3).to_string(index=False))
print()
if 'label' in d.columns:
    print('--- kategori vs status asli (0 = sehat, 1 = gagal) ---')
    print(pd.crosstab(d['kategori'], d['label']))
