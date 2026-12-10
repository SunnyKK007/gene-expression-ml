"""How much does feature-selection leakage inflate accuracy?

A common shortcut is to pick the "best" genes using the whole dataset and only then run
cross-validation. The test samples have already influenced which genes were chosen, so the
score is optimistic. With thousands of genes and around a hundred samples the effect is
large: on randomly shuffled labels, where no real signal exists, the leaky pipeline still
reports accuracy well above chance, while the correct pipeline stays at chance.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import Config
from .data import Data


def _clf():
    return LogisticRegression(C=0.1, max_iter=5000)


def _cv(seed: int):
    return StratifiedGroupKFold(5, shuffle=True, random_state=seed)


def leaky_score(X, y, groups=None, k: int = 50, seed: int = 0) -> float:
    """Select genes on ALL samples first, then cross-validate (the wrong way)."""
    groups = np.arange(len(y)) if groups is None else groups
    Xs = SelectKBest(f_classif, k=k).fit_transform(StandardScaler().fit_transform(X), y)
    pred = cross_val_predict(_clf(), Xs, y, cv=_cv(seed), groups=groups)
    return float(balanced_accuracy_score(y, pred))


def proper_score(X, y, groups=None, k: int = 50, seed: int = 0) -> float:
    """Select genes inside each training fold (the right way)."""
    groups = np.arange(len(y)) if groups is None else groups
    pipe = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=k), _clf())
    pred = cross_val_predict(pipe, X, y, cv=_cv(seed), groups=groups)
    return float(balanced_accuracy_score(y, pred))


def experiment(d: Data, cfg: Config) -> dict:
    X, y, g = d.X.to_numpy(), d.y.to_numpy(), d.groups.to_numpy()
    k, n = cfg.leakage_k, cfg.leakage_permutations
    rng = np.random.default_rng(cfg.seed)
    real = {"leaky": leaky_score(X, y, g, k, cfg.seed), "proper": proper_score(X, y, g, k, cfg.seed)}
    null = {"leaky": [], "proper": []}
    for i in range(n):
        yp = rng.permutation(y)  # shuffled labels: no real signal left
        null["leaky"].append(leaky_score(X, yp, g, k, seed=i))
        null["proper"].append(proper_score(X, yp, g, k, seed=i))
    chance = 1.0 / len(np.unique(y))
    return {
        "k": k,
        "chance": chance,
        "real_labels": real,
        "shuffled_mean": {m: float(np.mean(v)) for m, v in null.items()},
        "shuffled_p95": {m: float(np.percentile(v, 95)) for m, v in null.items()},
        # permutation p-value for the correct pipeline on real labels
        "p_value_proper": float((1 + sum(s >= real["proper"] for s in null["proper"])) / (1 + n)),
        "n_permutations": n,
    }
