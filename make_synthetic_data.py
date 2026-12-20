import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
os.makedirs('data_sintetis', exist_ok=True)
MODELS = ['V1-M1', 'V1-M2', 'V2-M1', 'V3-M1']

def make(n, failed):
    df = pd.DataFrame({
        'disk_id': [('f' if failed else 'h') + str(i) for i in range(n)],
        'node_id': rng.integers(0, 5000, n),
        'model': rng.choice(MODELS, n)})
    age = rng.gamma(2.0, 330 if failed else 250, n).astype(int)
    df['S1'] = age
    df['WAF'] = rng.lognormal(0.8 if failed else 0.6, 0.35, n)
    df['S4'] = (age * rng.lognormal(5, 0.6, n) * (1.4 if failed else 1)).astype(int)
    df['S5'] = rng.poisson(4.0 if failed else 1.5, n)
    lam = [0.4, 0.5, 0.9, 2.5, 0.4, 0.3, 0.2, 0.6, 0.2] if failed else [0.05, 0.02, 0.1, 0.3, 0.05, 0.02, 0.01, 0.05, 0.01]
    for c, l in zip(['S2', 'S3', 'S6', 'S7', 'S8', 'S9', 'S10', 'S11', 'S12'], lam):
        df[c] = rng.poisson(l, n)
    return df

make(40000, False).to_csv('data_sintetis/ssd_smart.csv', index=False)
make(800, True).to_csv('data_sintetis/ssd_failure_ticket.csv', index=False)