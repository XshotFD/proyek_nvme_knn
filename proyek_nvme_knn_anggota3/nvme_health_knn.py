import argparse
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data_prep import (
    SCENARIOS,
    RATIOS,
    load_data,
    split_indices,
    undersample,
)
from src.modeling import (
    train_knn,
    train_nb,
    risk_score,
    choose_thresholds,
)
from src.evaluation import (
    metrics,
    plot_k_curves,
    plot_best,
    importance,
)

warnings.filterwarnings("ignore")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluasi kesehatan NVMe menggunakan KNN dan Naive Bayes."
    )
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", default="hasil")
    parser.add_argument("--max-healthy", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Memuat data dan membagi indeks train, validation, dan test.
    df = load_data(args.data_dir, args.max_healthy, args.seed)
    y_all = df["label"].to_numpy()
    i_tr, i_val, i_te = split_indices(y_all, args.seed)

    rows = []
    kcurves = {}
    best = None

    # Uji semua kombinasi skenario, rasio undersampling, dan model.
    for scenario, features in SCENARIOS.items():
        X = df[features]

        Xtr, ytr = X.iloc[i_tr], y_all[i_tr]
        Xval, yval = X.iloc[i_val], y_all[i_val]
        Xte, yte = X.iloc[i_te], y_all[i_te]

        for ratio in RATIOS:
            Xb, yb = undersample(Xtr, ytr, ratio, args.seed)

            for model_name in ["KNN", "NB"]:
                if model_name == "KNN":
                    model, params, curves = train_knn(Xb, yb, args.seed)
                    for weight, curve in curves.items():
                        kcurves[(scenario, ratio, weight)] = curve
                else:
                    model = train_nb(Xb, yb)
                    params = {}

                # Ambang dipilih dari validation, evaluasi akhir pada test.
                p_val = risk_score(model, Xval)
                tau1, tau2 = choose_thresholds(yval, p_val)

                p_test = risk_score(model, Xte)
                result = metrics(yte, p_test, tau2)
                val_auc = roc_auc_score(yval, p_val)

                rows.append(
                    {
                        "skenario": scenario,
                        "rasio": f"{ratio}:1",
                        "model": model_name,
                        "parameter": str(params),
                        "tau1": tau1,
                        "tau2": tau2,
                        "val_roc_auc": val_auc,
                        **result,
                    }
                )

                print(
                    f"[{scenario} {ratio}:1 {model_name}] "
                    f"F1={result['f1']:.3f} "
                    f"P={result['precision']:.3f} "
                    f"R={result['recall']:.3f} "
                    f"AUC={result['roc_auc']:.3f} {params}"
                )

                # Pemilihan KNN terbaik hanya berdasarkan ROC-AUC validation.
                if model_name == "KNN" and (
                    best is None or val_auc > best["val_auc"]
                ):
                    best = {
                        "val_auc": val_auc,
                        "model": model,
                        "features": features,
                        "tau2": tau2,
                        "p_test": p_test,
                        "y_test": yte,
                        "X_test": Xte,
                    }

    if best is None:
        raise RuntimeError("Model KNN terbaik tidak berhasil diperoleh.")

    # Simpan tabel metrik seluruh kombinasi.
    metrics_path = os.path.join(args.out_dir, "hasil_metrik.csv")
    pd.DataFrame(rows).to_csv(metrics_path, index=False)

    # Simpan grafik evaluasi KNN terbaik.
    plot_k_curves(kcurves, args.out_dir)
    plot_best(
        best["y_test"],
        best["p_test"],
        best["tau2"],
        args.out_dir,
    )

    # Untuk permutation importance, pertahankan seluruh drive gagal.
    X_sample = best["X_test"]
    y_sample = best["y_test"]

    if len(X_sample) > 20000:
        positive = np.flatnonzero(y_sample == 1)
        negative = np.flatnonzero(y_sample == 0)

        number_negative = min(
            len(negative),
            max(0, 20000 - len(positive)),
        )
        sampled_negative = np.random.default_rng(args.seed).choice(
            negative,
            size=number_negative,
            replace=False,
        )
        selected = np.concatenate([positive, sampled_negative])
        X_sample = X_sample.iloc[selected]
        y_sample = y_sample[selected]

    importance(
        best["model"],
        X_sample,
        y_sample,
        best["features"],
        args.out_dir,
        args.seed,
    )

    print("Selesai. Hasil ada di folder", args.out_dir)


if __name__ == "__main__":
    main()
