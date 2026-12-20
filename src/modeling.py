import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import precision_recall_curve
from .data_prep import make_pipeline

K_GRID = [1, 3, 5, 7, 9, 15, 25]


def train_knn(Xb, yb, seed=42):
    n_splits = int(min(5, yb.sum()))
    cv = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    gs = GridSearchCV(make_pipeline(KNeighborsClassifier()),
                      {'clf__n_neighbors': K_GRID,
                       'clf__weights': ['uniform', 'distance']},
                      scoring='roc_auc', cv=cv, n_jobs=-1)
    gs.fit(Xb, yb)
    params = {k.replace('clf__', ''): v for k, v in gs.best_params_.items()}
    res = pd.DataFrame(gs.cv_results_)
    curves = {}
    for w in ['uniform', 'distance']:
        sub = res[res.param_clf__weights == w].sort_values('param_clf__n_neighbors')
        curves[w] = (sub.param_clf__n_neighbors.astype(int).values,
                     sub.mean_test_score.values)
    return gs.best_estimator_, params, curves


def train_nb(Xb, yb):
    return make_pipeline(GaussianNB()).fit(Xb, yb)


def risk_score(model, X):
    return model.predict_proba(X)[:, 1]


def choose_thresholds(y_val, p_val):
    prec, rec, thr = precision_recall_curve(y_val, p_val)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    tau2 = float(thr[np.argmax(f1)])
    ok = np.flatnonzero(rec[:-1] >= 0.90)
    tau1 = float(thr[ok[-1]]) if len(ok) else tau2 / 2
    if tau1 >= tau2:
        tau1 = tau2 / 2
    return tau1, tau2


def categorize(p, tau1, tau2):
    return np.where(p >= tau2, 'Berisiko', np.where(p >= tau1, 'Waspada', 'Sehat'))