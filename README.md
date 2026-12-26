# Prediksi Risiko Kegagalan dan Kesehatan SSD NVMe (KNN)

Tugas Besar Kecerdasan Buatan, Universitas Telkom TA 2026-2027.
Data: NVMe SSD Open Dataset (Alibaba), https://tianchi.aliyun.com/dataset/128972

## Instalasi
    pip install -r requirements.txt

## 1. Melatih dan mengevaluasi semua konfigurasi
Taruh ssd_smart.csv dan ssd_failure_ticket.csv di folder `data`, lalu:

    python nvme_health_knn.py --data-dir data --out-dir hasil

Keluaran di `hasil`: hasil_metrik.csv, pengaruh_K.png, roc_terbaik.png,
matriks_konfusi.png, permutation_importance.csv.

## 2. Menyimpan model terbaik (skenario B, rasio 5:1, K=25, pembobotan jarak)

    python latih_model_final.py --data-dir data

Menghasilkan `model/knn_B_5.joblib` dan `hasil_final/kategori_kesehatan.csv`
(sebaran Sehat/Waspada/Berisiko pada data uji). Metrik data uji yang tercetak harus
sama dengan baris konfigurasi terbaik di hasil_metrik.csv.
Untuk model yang hanya memakai 4 fitur penggunaan: `--skenario A`.

## 3. Memakai model pada dataset lain
Jalankan dari folder proyek (model memakai kode di folder `src`).

**a. Data baru berformat sama** (kolom WAF, S1, S2, ... S12):

    python predict_drive.py --model model/knn_B_5.joblib --input data_baru.csv --output hasil_prediksi.csv

**b. Nama kolom berbeda** (petakan nama_model=nama_kolom_anda):

    python predict_drive.py --model model/knn_A_5.joblib --input data_baru.csv --rename WAF=write_amp,S1=power_on_days,S4=controller_busy,S5=unsafe_shutdowns

**c. Data baru punya label** (1 = gagal, 0 = sehat), untuk menghitung metrik:

    python predict_drive.py --model model/knn_A_5.joblib --input data_baru.csv --rename ... --label-kolom failure

Keluaran: kolom `risiko_p`, `kesehatan_H` (= 1 - p), dan `kategori` pada hasil_prediksi.csv.

## Peringatan penting
- Fitur S1 sampai S12 adalah kode atribut milik dataset Alibaba. Hanya petakan kolom data
  baru yang artinya benar-benar sama (satuan dan cara menghitung), bukan sekadar mirip.
- Model dilatih dari SSD pusat data. Hasilnya belum teruji pada SSD jenis lain.
- Ambang kategori (tau1, tau2) ikut tersimpan di model dan dihitung dari data Alibaba.
  Pada data lain proporsi drive gagal bisa berbeda, jadi sebaran kategori perlu ditafsirkan hati-hati.
- Fitur yang tidak ada pada data baru diisi median data latih oleh pipeline. Program berhenti
  jika lebih dari separuh fitur tidak ada.

## Pengujian cepat
    python cek_data.py        # pembagian data tidak tumpang tindih
    python cek_pipeline.py    # pipeline pra-pemrosesan
    python check_modeling.py  # modul model (butuh data_sintetis, buat dengan src/make_synthetic_data.py)

## 4. Memisahkan data 60:20:20 dan demo video
Pembagian sama persis dengan program utama (seed 42):

    python ekspor_split.py --data-dir data

Membuat folder `split/` berisi data_latih.csv, data_validasi.csv, data_uji.csv, dan data_uji_demo.csv
(sampel 20 gagal + 180 sehat dari data uji, diperkaya agar kasus gagal terlihat di video).
Metrik resmi laporan tetap dari seluruh data_uji.csv.

Demo prediksi pada sampel data uji:

    python latih_model_final.py --data-dir data
    python predict_drive.py --model model/knn_B_5.joblib --input split/data_uji_demo.csv --output split/demo_prediksi.csv --label-kolom label --ringkas

Verifikasi: menjalankan predict_drive.py pada split/data_uji.csv (seluruh data uji) harus memberi
metrik yang sama dengan baris KNN terbaik di Tabel 2 laporan (precision 0,486, recall 0,362).

Menampilkan contoh drive dari hasil demo (untuk video):

    python tampilkan_contoh.py
