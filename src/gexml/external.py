"""External validation: train on one study, test on an independent study of the same cancer.

Cross-validation inside one study can't show whether a model survives a new hospital, new
patients and a new lab batch. Here the model is tuned and fitted on the whole training study
and then scored, untouched, on a second study.

Batch effects: two studies can differ in overall expression levels for technical reasons. We
compare (a) no adjustment and (b) per-study standardisation, where each gene is z-scored
within its own study. (b) uses only the test study's expression values, never its labels,
so it can be applied to a new cohort before any outcome is known.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from .config import Config
from .data import Data, load
from .pipeline import build, has_proba, scores
from .stats import bootstrap_ci, classification_metrics


def _zscore(X: np.ndarray) -> np.ndarray:
    sd = X.std(axis=0)
    return (X - X.mean(axis=0)) / np.where(sd == 0, 1, sd)


def validate(train: Data, test: Data, cfg: Config, model: str = "logreg") -> dict:
    out = {"train": train.name, "test": test.name, "model": model,
           "n_train": len(train.y), "n_test": len(test.y)}
    for mode in ("none", "per_study_z"):
        Xtr, Xte = train.X.to_numpy(), test.X[train.X.columns].to_numpy()
        if mode == "per_study_z":
            Xtr, Xte = _zscore(Xtr), _zscore(Xte)
        pipe, grid = build(model, cfg.seed, cfg.variance_top_k, cfg.k_grid)
        search = GridSearchCV(pipe, grid, scoring="balanced_accuracy", n_jobs=cfg.n_jobs,
                              cv=StratifiedGroupKFold(cfg.inner_folds, shuffle=True, random_state=cfg.seed))
        search.fit(Xtr, train.y.to_numpy(), groups=train.groups.to_numpy())
        best = search.best_estimator_
        classes = best.classes_
        yte = test.y.to_numpy()
        pred = best.predict(Xte)
        s = scores(best, Xte)
        m = classification_metrics(yte, pred, s, classes, s if has_proba(best) else None)
        m["ci95_balanced_accuracy"] = bootstrap_ci(yte, pred, n=cfg.bootstrap, seed=cfg.seed)
        m["best_params"] = search.best_params_
        m["confusion"] = {"labels": list(classes), "matrix": confusion_matrix(yte, pred, labels=classes).tolist()}
        out[mode] = m
    return out


def run(cfg: Config) -> dict:
    return {f"{tr}->{te}": validate(load(tr), load(te), cfg) for tr, te in cfg.external.items()}
