import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from src.data_prep import SCENARIOS, load_data, split_indices, make_pipeline, undersample

df = load_data('data')
y = df.label.values
i_tr, i_val, i_te = split_indices(y)
feats = SCENARIOS['A']
Xb, yb = undersample(df[feats].iloc[i_tr], y[i_tr], 1)

pipe = make_pipeline(KNeighborsClassifier(n_neighbors=5))
pipe.fit(Xb, yb)                                   # belajar dari data latih saja
Z = pipe[:-1].transform(df[feats].iloc[i_val])     # keluaran tiga tahap pengolahan fitur
print(Z.shape, 'nilai kosong:', np.isnan(Z).sum())
print(Z.mean(axis=0).round(2), Z.std(axis=0).round(2))