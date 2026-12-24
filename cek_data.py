
from src.data_prep import (
    load_data,
    split_indices,
    undersample,
    make_pipeline,
    SCENARIOS
)
from sklearn.neighbors import KNeighborsClassifier

# Memuat dataset
df = load_data("data")
y = df["label"].values

# Membagi dataset
i_tr, i_val, i_te = split_indices(y)

# Memastikan tidak ada data yang tumpang tindih
assert len(set(i_tr) & set(i_val)) == 0
assert len(set(i_tr) & set(i_te)) == 0
assert len(set(i_val) & set(i_te)) == 0

print("\n=== PEMERIKSAAN PEMBAGIAN DATA ===")

for nama, idx in [
    ("latih", i_tr),
    ("validasi", i_val),
    ("uji", i_te)
]:
    print(
        nama,
        len(idx),
        "Proporsi gagal:",
        y[idx].mean()
    )

# Menyiapkan data training
y_train = y[i_tr]

print("\n=== PENGUJIAN PIPELINE KNN ===")

for nama, fitur in SCENARIOS.items():
    print(f"\nSkenario {nama}")
    print("Fitur:", fitur)

    # Mengambil fitur training
    X_train = df.iloc[i_tr][fitur]

    # Undersampling rasio 1:1
    X_balanced, y_balanced = undersample(
        X_train, y_train, ratio=1
    )

    # Membuat pipeline KNN
    model = make_pipeline(
        KNeighborsClassifier(
            n_neighbors=5,
            n_jobs=-1
        )
    )

    # Melatih model
    model.fit(X_balanced, y_balanced)

    # Menguji prediksi pada sebagian data validation
    X_val = df.iloc[i_val][fitur].iloc[:200]
    prediksi = model.predict(X_val)

    print("Jumlah data training:", len(y_balanced))
    print("Jumlah fitur:", len(fitur))
    print("Jumlah prediksi:", len(prediksi))
    print("Jumlah prediksi sehat:", (prediksi == 0).sum())
    print("Jumlah prediksi gagal:", (prediksi == 1).sum())

print("\n=== PENGUJIAN PIPELINE SELESAI ===")
