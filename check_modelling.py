import pandas as pd
from src.data_prep import SCENARIOS, load_data, split_indices, undersample
from src.modelling import train_knn, train_nb, risk_score, choose_thresholds, categorize

df = load_data('data_sintetis')
y = df.label.values
i_tr, i_val, i_te = split_indices(y)
feats = SCENARIOS['B']
Xb, yb = undersample(df[feats].iloc[i_tr], y[i_tr], 1)
model, params, curves = train_knn(Xb, yb)
p = risk_score(model, df[feats].iloc[i_val])
tau1, tau2 = choose_thresholds(y[i_val], p)
print(params, tau1, tau2)
assert ((p >= 0) & (p <= 1)).all()
assert tau1 < tau2
print(pd.Series(categorize(p, tau1, tau2)).value_counts())