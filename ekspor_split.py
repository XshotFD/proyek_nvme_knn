"""Memisahkan data menjadi latih / validasi / uji (60:20:20) dan menyimpannya sebagai CSV.

Pembagian SAMA PERSIS dengan nvme_health_knn.py dan latih_model_final.py
(fungsi split_indices dengan seed 42), sehingga data_uji.csv adalah data uji yang dipakai di laporan.

    python ekspor_split.py --data-dir data

Keluaran di folder split/:
    data_latih.csv, data_validasi.csv, data_uji.csv   (semua kolom asli + kolom label: 0 sehat, 1 gagal)
    data_uji_demo.csv   sampel kecil dari data uji untuk demo video (default 20 gagal + 180 sehat)

PENTING: data_uji_demo.csv sengaja diperkaya drive gagal agar kasusnya terlihat di video.
Metrik resmi laporan tetap dari seluruh data_uji.csv, bukan dari sampel demo ini.
"""
import argparse
import os
import numpy as np
from src.data_prep import load_data, split_indices

ap = argparse.ArgumentParser()
ap.add_argument('--data-dir', required=True)
ap.add_argument('--out-dir', default='split')
ap.add_argument('--demo-gagal', type=int, default=20)
ap.add_argument('--demo-sehat', type=int, default=180)
ap.add_argument('--max-healthy', type=int, default=0)
ap.add_argument('--seed', type=int, default=42)
a = ap.parse_args()

df = load_data(a.data_dir, a.max_healthy, a.seed)
y = df.label.values
i_tr, i_val, i_te = split_indices(y, a.seed)

os.makedirs(a.out_dir, exist_ok=True)
for nama, idx in [('latih', i_tr), ('validasi', i_val), ('uji', i_te)]:
    sub = df.iloc[idx]
    sub.to_csv(os.path.join(a.out_dir, 'data_%s.csv' % nama), index=False)
    print('data_%s.csv: %d baris, %d gagal (%.2f%%)' % (nama, len(sub), sub.label.sum(), 100 * sub.label.mean()))

# sampel demo dari data uji
rng = np.random.default_rng(a.seed)
uji = df.iloc[i_te]
gagal = uji[uji.label == 1]
sehat = uji[uji.label == 0]
demo = uji.loc[np.concatenate([
    rng.choice(gagal.index.values, size=min(a.demo_gagal, len(gagal)), replace=False),
    rng.choice(sehat.index.values, size=min(a.demo_sehat, len(sehat)), replace=False)])]
demo = demo.sample(frac=1, random_state=a.seed)
demo.to_csv(os.path.join(a.out_dir, 'data_uji_demo.csv'), index=False)
print('data_uji_demo.csv: %d baris (%d gagal)' % (len(demo), demo.label.sum()))
