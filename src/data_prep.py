import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

USAGE = ['WAF', 'S1', 'S4', 'S5']
ERRORS = ['S2', 'S3', 'S6', 'S7', 'S8', 'S9', 'S10', 'S11', 'S12']
SCENARIOS = {'A': USAGE, 'B': USAGE + ERRORS}
RATIOS = [1, 5]   # rasio sehat:gagal pada data latih



def load_data(data_dir, max_healthy=0, seed=42):
    healthy = pd.read_csv(os.path.join(data_dir, 'ssd_smart.csv'))
    failed = pd.read_csv(os.path.join(data_dir, 'ssd_failure_ticket.csv'))

    healthy['label'] = 0
    failed['label'] = 1

    df = pd.concat([failed, healthy], ignore_index=True)

    df = df.drop_duplicates(
        subset=['disk_id', 'node_id'],
        keep='first'
    )

        # Mengubah fitur SMART menjadi numerik
    for c in USAGE + ERRORS:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    # Mengubah infinity menjadi missing value
    df[USAGE + ERRORS] = df[USAGE + ERRORS].replace(
        [np.inf, -np.inf],
        np.nan
    )
    if max_healthy and (df.label == 0).sum() > max_healthy:
        h = df[df.label == 0].sample(max_healthy, random_state=seed)
        df = pd.concat([df[df.label == 1], h], ignore_index=True)

    print(df.label.value_counts())

    return df.reset_index(drop=True)


def split_indices(y, seed=42):
    # 80:20 berstrata (latih/uji); 25% data latih menjadi validasi
    idx = np.arange(len(y))
    i_trfull, i_te = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
    i_tr, i_val = train_test_split(i_trfull, test_size=0.25,
                                   stratify=y[i_trfull], random_state=seed)
    return i_tr, i_val, i_te


def log1p_clip(X):
    return np.log1p(np.clip(X, 0, None))


def make_pipeline(clf):
    return Pipeline([('imp', SimpleImputer(strategy='median')),
                     ('log', FunctionTransformer(log1p_clip)),
                     ('scale', StandardScaler()),
                     ('clf', clf)])


def undersample(X, y, ratio, seed=42):
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    neg = rng.choice(neg, size=min(len(neg), ratio * len(pos)), replace=False)
    idx = np.concatenate([pos, neg])
    rng.shuffle(idx)
    return X.iloc[idx], y[idx]