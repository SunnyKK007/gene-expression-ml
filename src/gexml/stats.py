"""Metrics and statistical tests."""

from __future__ import annotations

import numpy as np
from scipy import stats as st
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score


def ovr_auc(y: np.ndarray, s: np.ndarray, classes: np.ndarray) -> float:
    """Macro one-vs-rest ROC AUC from probabilities or decision scores (AUC only uses ranks)."""
    aucs = [roc_auc_score(y == c, s[:, j]) for j, c in enumerate(classes) if 0 < (y == c).sum() < len(y)]
    if not aucs:
        raise ValueError("AUC needs at least one class with both positives and negatives")
    return float(np.mean(aucs))


def brier(y: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> float:
    """Multi-class Brier score: mean squared error of the probability vector (0 is perfect)."""
    onehot = (y[:, None] == classes[None, :]).astype(float)
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def ece(y: np.ndarray, proba: np.ndarray, classes: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error of the top predicted class (equal-width confidence bins)."""
    conf = proba.max(axis=1)
    correct = classes[proba.argmax(axis=1)] == y
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(correct[idx == b].mean() - conf[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def classification_metrics(y, pred, s, classes, proba=None) -> dict[str, float]:
    y, pred = np.asarray(y), np.asarray(pred)
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "auc_ovr": ovr_auc(y, s, classes),
    }
    if proba is not None:
        out["brier"] = brier(y, proba, classes)
        out["ece"] = ece(y, proba, classes)
    return out


def bootstrap_ci(y, pred, fn=balanced_accuracy_score, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap over test samples, stratified by class. It covers test-sample
    noise only, not the variability from retraining on different training sets."""
    rng = np.random.default_rng(seed)
    y, pred = np.asarray(y), np.asarray(pred)
    groups = [np.flatnonzero(y == c) for c in np.unique(y)]
    vals = np.empty(n)
    for i in range(n):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        vals[i] = fn(y[idx], pred[idx])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def corrected_ttest(a: np.ndarray, b: np.ndarray, test_frac: float) -> tuple[float, float]:
    """Nadeau & Bengio (2003) corrected resampled t-test on paired per-fold scores.

    Plain t-tests on CV folds are over-confident because training sets overlap; the
    correction inflates the variance by (1/J + n_test/n_train). Returns (mean diff, p)."""
    d = np.asarray(a) - np.asarray(b)
    j = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return float(d.mean()), 1.0 if d.mean() == 0 else 0.0
    t = d.mean() / np.sqrt((1 / j + test_frac / (1 - test_frac)) * var)
    return float(d.mean()), float(2 * st.t.sf(abs(t), df=j - 1))


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (controls family-wise error)."""
    order = sorted(pvals, key=pvals.get)
    m, out, running = len(order), {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


def mcnemar(y, a, b) -> dict:
    """Exact McNemar test on the samples where exactly one of two models is right."""
    a_ok, b_ok = np.asarray(a) == np.asarray(y), np.asarray(b) == np.asarray(y)
    n01, n10 = int(np.sum(a_ok & ~b_ok)), int(np.sum(~a_ok & b_ok))
    p = st.binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"only_a_right": n01, "only_b_right": n10, "p": float(p)}
