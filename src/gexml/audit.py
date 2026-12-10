"""Label audit: can the model find wrong labels on its own?

We train on CuMiDa's ORIGINAL labels and get out-of-fold probabilities (each sample is scored
by a model that never saw it). A sample is flagged when the model gives its stated label a
probability below `threshold` while another class gets most of the probability. This is the
idea behind confident learning (Northcutt et al., 2021), in its simplest form.

We then compare the flagged samples with the corrections found independently in the GEO
records (labels.py), which tells us how well the audit would work on data with no GEO check.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import Config
from .data import load
from .labels import cumida_canonical, label_table


def audit(name: str, cfg: Config, threshold: float = 0.2) -> dict:
    d = load(name, include_excluded=True)
    lab = label_table(name).set_index("sample").loc[d.X.index]
    given = lab["cumida_label"].map(cumida_canonical).to_numpy()
    X, g = d.X.to_numpy(), d.groups.to_numpy()
    pipe = Pipeline([("scale", StandardScaler()), ("select", SelectKBest(f_classif, k=200)),
                     ("clf", LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))])
    cv = StratifiedGroupKFold(cfg.outer_folds, shuffle=True, random_state=cfg.seed)
    proba = cross_val_predict(pipe, X, given, cv=cv, groups=g, method="predict_proba")
    classes = np.unique(given)
    p_given = proba[np.arange(len(given)), np.searchsorted(classes, given)]
    suggested = classes[proba.argmax(axis=1)]
    flagged = (p_given < threshold) & (suggested != given)
    geo_changed = (lab["label"].to_numpy() != given) | (lab["exclude"].to_numpy() == 1)
    tp = int((flagged & geo_changed).sum())
    rows = [{"sample": s, "cumida_label": gv, "suggested": sg, "p_cumida_label": round(float(p), 3),
             "geo_label": gl, "excluded": int(ex)}
            for s, gv, sg, p, gl, ex, f in zip(d.X.index, given, suggested, p_given, lab["label"],
                                               lab["exclude"], flagged, strict=True) if f]
    return {
        "threshold": threshold,
        "flagged": int(flagged.sum()),
        "geo_corrections": int(geo_changed.sum()),
        "flagged_and_confirmed_by_geo": tp,
        "precision": tp / max(1, int(flagged.sum())),
        "recall": tp / max(1, int(geo_changed.sum())),
        "samples": rows,
    }
