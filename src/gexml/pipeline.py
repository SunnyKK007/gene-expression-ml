"""Model pipelines. Every step that learns from data sits inside the pipeline, so during
cross-validation it is fitted on the training fold only."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


class TopVariance(BaseEstimator, TransformerMixin):
    """Keep the k columns with the highest variance in the data it is fitted on (label-free)."""

    def __init__(self, k: int = 2000):
        self.k = k

    def fit(self, X, y=None):
        X = np.asarray(X)
        k = min(self.k, X.shape[1])
        self.support_ = np.sort(np.argsort(X.var(axis=0))[::-1][:k])
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.support_]


# name -> (classifier factory taking a seed, extra hyper-parameter grid)
REGISTRY: dict[str, tuple[Callable[[int], object], dict[str, list]]] = {
    "logreg": (
        lambda seed: LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000),
        {"clf__C": [0.01, 0.1, 1.0]},
    ),
    "linear_svm": (
        lambda seed: LinearSVC(C=0.01, class_weight="balanced", max_iter=20000, random_state=seed),
        {"clf__C": [0.001, 0.01, 0.1]},
    ),
    "random_forest": (
        lambda seed: RandomForestClassifier(
            n_estimators=500, max_features="sqrt", class_weight="balanced", n_jobs=1, random_state=seed
        ),
        {},
    ),
    "hist_gb": (
        lambda seed: HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.1, max_leaf_nodes=15, class_weight="balanced",
            early_stopping=False, random_state=seed,
        ),
        {},
    ),
    "knn": (lambda seed: KNeighborsClassifier(n_neighbors=5), {"clf__n_neighbors": [3, 5, 9]}),
    # predicts class frequencies from the training fold; the floor every model must beat
    "majority": (lambda seed: DummyClassifier(strategy="prior"), {}),
}
MODELS = tuple(REGISTRY)


def build(model: str, seed: int = 0, variance_top_k: int = 2000,
          k_grid: list[int] | None = None) -> tuple[Pipeline, dict[str, list]]:
    """Return (pipeline, hyper-parameter grid) for a model name."""
    if model not in REGISTRY:
        raise ValueError(f"unknown model {model!r}; choose from {MODELS}")
    factory, extra = REGISTRY[model]
    k_grid = k_grid or [50, 200, 1000]
    if model == "hist_gb":  # boosting is slow on 1000 genes and never picked it in tuning
        k_grid = [k for k in k_grid if k <= 200] or k_grid[:1]
    if model == "majority":
        k_grid = k_grid[:1]
    pipe = Pipeline(
        [
            ("var", TopVariance(variance_top_k)),
            ("scale", StandardScaler()),
            ("select", SelectKBest(f_classif, k=k_grid[0])),
            ("clf", factory(seed)),
        ]
    )
    return pipe, {"select__k": list(k_grid), **extra}


def has_proba(pipe: Pipeline) -> bool:
    return hasattr(pipe.named_steps["clf"], "predict_proba")


def scores(pipe: Pipeline, X) -> np.ndarray:
    """Per-class scores: probabilities if the model has them, otherwise decision values."""
    if has_proba(pipe):
        return pipe.predict_proba(X)
    s = pipe.decision_function(X)
    return s if s.ndim == 2 else np.column_stack([-s, s])
