"""Train a final model on a whole dataset, save it with metadata, and score new samples.

The saved bundle holds the fitted pipeline plus everything needed to use it safely later:
the exact probe list and order, the classes, the hyper-parameters chosen by grouped CV,
the sklearn version and the hash of the training data.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from .config import PATHS, Config
from .data import load
from .pipeline import build, has_proba

log = logging.getLogger(__name__)


def train(name: str, cfg: Config, model: str = "logreg") -> Path:
    d = load(name)
    pipe, grid = build(model, cfg.seed, cfg.variance_top_k, cfg.k_grid)
    search = GridSearchCV(pipe, grid, scoring="balanced_accuracy", n_jobs=cfg.n_jobs,
                          cv=StratifiedGroupKFold(cfg.inner_folds, shuffle=True, random_state=cfg.seed))
    search.fit(d.X.to_numpy(), d.y.to_numpy(), groups=d.groups.to_numpy())
    data_hash = hashlib.sha256(pd.util.hash_pandas_object(d.X, index=True).values.tobytes()).hexdigest()
    meta = {
        "dataset": name,
        "model": model,
        "classes": list(search.best_estimator_.classes_),
        "probes": list(d.X.columns),
        "best_params": search.best_params_,
        "inner_cv_balanced_accuracy": float(search.best_score_),
        "n_samples": int(len(d.y)),
        "sklearn_version": sklearn.__version__,
        "training_data_sha256": data_hash,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "intended_use": "research only; not for diagnosis",
    }
    PATHS.models.mkdir(parents=True, exist_ok=True)
    out = PATHS.models / f"{name}-{model}-{data_hash[:8]}.joblib"
    joblib.dump({"pipeline": search.best_estimator_, "meta": meta}, out)
    out.with_suffix(".json").write_text(json.dumps({k: v for k, v in meta.items() if k != "probes"}, indent=2) + "\n")
    return out


def predict(model_path: Path, csv_path: Path) -> pd.DataFrame:
    """Score samples in a CSV (rows = samples, first column = sample id, other columns = probes)."""
    bundle = joblib.load(model_path)
    pipe, meta = bundle["pipeline"], bundle["meta"]
    if meta["sklearn_version"] != sklearn.__version__:
        log.warning("model trained with scikit-learn %s, running %s", meta["sklearn_version"], sklearn.__version__)
    df = pd.read_csv(csv_path, index_col=0)
    missing = [p for p in meta["probes"] if p not in df.columns]
    if missing:
        raise ValueError(f"{len(missing)} probes the model needs are missing, e.g. {missing[:5]}")
    extra = len(df.columns) - len(meta["probes"])
    if extra > 0:
        log.info("ignoring %d extra columns", extra)
    X = df[meta["probes"]].to_numpy(dtype=np.float32)
    out = pd.DataFrame({"prediction": pipe.predict(X)}, index=df.index)
    if has_proba(pipe):
        proba = pipe.predict_proba(X)
        for j, c in enumerate(pipe.classes_):
            out[f"p_{c}"] = proba[:, j].round(4)
        out["confidence"] = proba.max(axis=1).round(4)
    return out
