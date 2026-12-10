"""Repeated, patient-grouped nested cross-validation.

Outer loop: StratifiedGroupKFold gives an honest estimate on patients the model never saw
(tumour and matched normal from one patient always land in the same fold).
Inner loop: GridSearchCV picks hyper-parameters (number of genes, regularisation) on the outer
training fold only, again grouped by patient.
Repeats: the whole procedure runs `repeats` times with different shuffles; we report the
mean and standard deviation across repeats, which captures split-to-split variability that a
single CV run hides.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from .config import Config
from .data import Data
from .pipeline import build, has_proba, scores
from .stats import bootstrap_ci, classification_metrics


@dataclass
class CVResult:
    model: str
    classes: list[str]
    summary: dict[str, dict[str, float]]          # metric -> {"mean", "sd"} across repeats
    repeats: list[dict[str, float]]                # pooled out-of-fold metrics per repeat
    fold_balanced_accuracy: list[float]            # every outer fold of every repeat (paired across models)
    ci95_balanced_accuracy_repeat0: tuple[float, float]
    best_params: list[dict]
    oof_pred: list[list[str]]                      # per repeat
    oof_proba: list[list[list[float]]] | None      # per repeat (only for probabilistic models)
    selected: list[list[str]] = field(default_factory=list)  # genes chosen in each outer fold
    test_frac: float = 0.2


def nested_cv(d: Data, model: str, cfg: Config) -> CVResult:
    X, y, g = d.X.to_numpy(), d.y.to_numpy(), d.groups.to_numpy()
    classes = np.unique(y)
    rep_metrics, fold_bal, params, selected, preds, probas = [], [], [], [], [], []
    ci = (float("nan"), float("nan"))
    for r in range(cfg.repeats):
        seed = cfg.seed + r
        oof_pred = np.empty(len(y), dtype=object)
        oof_s = np.zeros((len(y), len(classes)))
        outer = StratifiedGroupKFold(cfg.outer_folds, shuffle=True, random_state=seed)
        prob_model = None
        for train, test in outer.split(X, y, g):
            pipe, grid = build(model, seed, cfg.variance_top_k, cfg.k_grid)
            prob_model = has_proba(pipe)
            search = GridSearchCV(
                pipe, grid, scoring="balanced_accuracy", n_jobs=cfg.n_jobs, refit=True,
                cv=StratifiedGroupKFold(cfg.inner_folds, shuffle=True, random_state=seed),
            )
            search.fit(X[train], y[train], groups=g[train])
            best = search.best_estimator_
            if list(best.classes_) != list(classes):
                raise RuntimeError(f"fold is missing a class: {best.classes_} vs {classes}")
            oof_pred[test] = best.predict(X[test])
            oof_s[test] = scores(best, X[test])
            fold_bal.append(classification_metrics(y[test], oof_pred[test].astype(str), oof_s[test],
                                                   classes)["balanced_accuracy"])
            params.append(search.best_params_)
            var_idx = best.named_steps["var"].support_
            selected.append(list(d.X.columns[var_idx[best.named_steps["select"].get_support()]]))
        oof_pred = oof_pred.astype(str)
        proba = oof_s if prob_model else None
        rep_metrics.append(classification_metrics(y, oof_pred, oof_s, classes, proba))
        preds.append(list(oof_pred))
        probas.append(np.round(oof_s, 5).tolist() if prob_model else None)
        if r == 0:
            ci = bootstrap_ci(y, oof_pred, n=cfg.bootstrap, seed=cfg.seed)
    keys = rep_metrics[0].keys()
    summary = {k: {"mean": float(np.mean([m[k] for m in rep_metrics])),
                   "sd": float(np.std([m[k] for m in rep_metrics], ddof=1)) if len(rep_metrics) > 1 else 0.0}
               for k in keys}
    return CVResult(
        model=model, classes=list(classes), summary=summary, repeats=rep_metrics,
        fold_balanced_accuracy=fold_bal, ci95_balanced_accuracy_repeat0=ci, best_params=params,
        oof_pred=preds, oof_proba=probas if probas[0] is not None else None, selected=selected,
        test_frac=1 / cfg.outer_folds,
    )
