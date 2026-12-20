# Proyek NVMe Health KNN

Proyek ini mengevaluasi kesehatan drive NVMe menggunakan K-Nearest Neighbors (KNN)
dan Naive Bayes, dengan membandingkan skenario fitur serta rasio undersampling.

## Instalasi

```bash
pip install pandas numpy scikit-learn matplotlib
```

## Menjalankan

```bash
python nvme_health_knn.py --data-dir data --out-dir hasil
```

Opsional, batasi jumlah data sehat agar proses lebih ringan:

```bash
python nvme_health_knn.py --data-dir data --out-dir hasil --max-healthy 100000
```

**Catatan:** `src/data_prep.py` dan `src/modeling.py` pada paket ini masih berupa
kerangka kontrak. Ganti dengan implementasi final dari Anggota 1 dan Anggota 2
sebelum menjalankan eksperimen.
