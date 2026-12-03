"""The paper's evaluation protocol, generalised to any sklearn classifier.

Per repeat: stratified 75/25 split, under-sample normal users in the training set
to a 1:1 ratio, fit, score ROC AUC and PR AUC (average precision) on the untouched
test set. Hyper-parameters come from one grid search with 10-fold CV on the first
repeat's training set, as in the paper. Permutation importance uses ROC AUC and
10 shuffles per feature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split

RF_GRID = {
    "max_depth": list(range(3, 11)),
    "max_features": [3, 4, 5, 6],
    "min_samples_leaf": [1, 3, 5],
}


def undersample(X, y, rng):
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    n = min(len(pos), len(neg))
    keep = np.concatenate([rng.choice(pos, n, replace=False), rng.choice(neg, n, replace=False)])
    return X.iloc[keep], y.iloc[keep]


def tune_rf(X, y, seed=0):
    grid = {**RF_GRID, "max_features": [m for m in RF_GRID["max_features"] if m <= X.shape[1]] or [X.shape[1]]}
    rng = np.random.default_rng(seed)
    Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    Xb, yb = undersample(Xtr, ytr, rng)
    gs = GridSearchCV(RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=1),
                      grid, scoring="roc_auc", cv=10, n_jobs=-1)
    gs.fit(Xb, yb)
    return gs.best_estimator_.set_params(n_jobs=-1), gs.best_params_


def precision_at_frac(y, p, frac=0.10):
    """Share of true fraud among the top `frac` highest-scored users: what a review
    team with capacity for 10% of accounts would actually catch."""
    k = max(1, int(round(len(y) * frac)))
    return float(y[np.argsort(-p)[:k]].mean())


def evaluate(model, X: pd.DataFrame, y: pd.Series, repeats=100, importance=False, seed=0):
    rng = np.random.default_rng(seed)
    roc, pr, top, imps = [], [], [], []
    for r in range(repeats):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed + r)
        Xb, yb = undersample(Xtr, ytr, rng)
        m = clone(model).fit(Xb, yb)
        p = m.predict_proba(Xte)[:, 1]
        roc.append(roc_auc_score(yte, p))
        pr.append(average_precision_score(yte, p))
        top.append(precision_at_frac(yte.to_numpy(), p))
        if importance:
            pi = permutation_importance(m, Xte, yte, scoring="roc_auc", n_repeats=10, random_state=r, n_jobs=-1)
            imps.append(pi.importances_mean)
    out = dict(roc_mean=float(np.mean(roc)), roc_sd=float(np.std(roc)),
               pr_mean=float(np.mean(pr)), pr_sd=float(np.std(pr)),
               p_at_10=float(np.mean(top)), pos=int(y.sum()), neg=int((y == 0).sum()), prevalence=float(y.mean()))
    if importance:
        out["importance"] = dict(zip(X.columns, np.mean(imps, axis=0).round(4).tolist()))
    return out


def fit_eval_fixed(model, Xtr, ytr, Xte, yte, seed=0):
    """Train on one graph and test on another (used for OTC -> Alpha transfer)."""
    Xb, yb = undersample(Xtr, ytr, np.random.default_rng(seed))
    p = clone(model).fit(Xb, yb).predict_proba(Xte)[:, 1]
    return dict(roc=float(roc_auc_score(yte, p)), pr=float(average_precision_score(yte, p)),
                prevalence=float(yte.mean()))
