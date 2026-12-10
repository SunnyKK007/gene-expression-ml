import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from gexml.config import Config
from gexml.data import Data
from gexml.evaluate import nested_cv
from gexml.leakage import leaky_score, proper_score
from gexml.model_io import predict
from gexml.pipeline import MODELS, TopVariance, build
from gexml.signature import _best_symbol
from gexml.stats import bootstrap_ci, brier, corrected_ttest, ece, holm, mcnemar, ovr_auc


def _data(n=60, p=300, classes=3, signal=2.0, seed=0, paired=False) -> Data:
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(classes), n // classes)
    X = rng.normal(size=(len(y), p))
    for c in range(classes):  # each class shifts its own block of 5 genes
        X[y == c, 5 * c : 5 * c + 5] += signal
    idx = [f"s{i}" for i in range(len(y))]
    groups = [f"g{i // 2}" for i in range(len(y))] if paired else idx
    return Data("toy", pd.DataFrame(X, columns=[f"p{i}" for i in range(p)], index=idx),
                pd.Series([f"c{v}" for v in y], index=idx), pd.Series(groups, index=idx))


def _cfg(**kw) -> Config:
    base = dict(datasets=["toy"], models=["logreg"], outer_folds=3, inner_folds=2, repeats=2,
                n_jobs=1, k_grid=[5, 20], variance_top_k=200, bootstrap=100)
    return Config(**{**base, **kw})


def test_top_variance_uses_fit_data_only():
    X_fit = np.zeros((10, 4))
    X_fit[:, 2] = np.arange(10)
    tv = TopVariance(1).fit(X_fit)
    assert tv.support_.tolist() == [2]
    X_new = np.zeros((3, 4))
    X_new[:, 0] = [100, -100, 50]
    assert tv.transform(X_new).tolist() == [[0.0], [0.0], [0.0]]


@pytest.mark.parametrize("model", MODELS)
def test_every_model_builds_and_fits(model):
    d = _data()
    pipe, grid = build(model, variance_top_k=100, k_grid=[20])
    pipe.fit(d.X.to_numpy(), d.y.to_numpy())
    assert len(pipe.predict(d.X.to_numpy())) == len(d.y)
    assert all(k.split("__")[0] in pipe.named_steps for k in grid)


def test_nested_cv_finds_signal_and_reports_repeats():
    r = nested_cv(_data(signal=3.0), "logreg", _cfg())
    assert r.summary["balanced_accuracy"]["mean"] > 0.9
    assert len(r.repeats) == 2 and len(r.fold_balanced_accuracy) == 6
    assert r.oof_proba is not None and "brier" in r.summary
    lo, hi = r.ci95_balanced_accuracy_repeat0
    assert lo <= r.repeats[0]["balanced_accuracy"] <= hi


def test_nested_cv_is_deterministic():
    a = nested_cv(_data(), "linear_svm", _cfg(repeats=1))
    b = nested_cv(_data(), "linear_svm", _cfg(repeats=1))
    assert a.oof_pred == b.oof_pred and a.summary == b.summary


def test_grouped_folds_keep_patients_together():
    d = _data(paired=True)
    cv = StratifiedGroupKFold(3, shuffle=True, random_state=0)
    for train, test in cv.split(d.X, d.y, d.groups):
        assert not set(d.groups.iloc[train]) & set(d.groups.iloc[test])


def test_leaky_selection_beats_chance_on_noise_but_proper_does_not():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2000))
    y = np.repeat([0, 1], 30)
    assert leaky_score(X, y, k=20) > 0.75
    assert proper_score(X, y, k=20) < 0.7


def test_ovr_auc_matches_sklearn_for_probabilities():
    rng = np.random.default_rng(1)
    y = np.array(list("aabbccaabbcc"))
    s = rng.random((12, 3))
    s /= s.sum(1, keepdims=True)
    assert ovr_auc(y, s, np.array(list("abc"))) == pytest.approx(
        roc_auc_score(y, s, multi_class="ovr", average="macro"))


def test_brier_and_ece_perfect_and_worst():
    classes = np.array(["a", "b"])
    y = np.array(["a", "b"])
    assert brier(y, np.array([[1.0, 0.0], [0.0, 1.0]]), classes) == 0
    assert brier(y, np.array([[0.0, 1.0], [1.0, 0.0]]), classes) == 2
    assert ece(y, np.array([[1.0, 0.0], [0.0, 1.0]]), classes) == pytest.approx(0)


def test_mcnemar_counts_and_p():
    y = np.array([1] * 10)
    a = np.array([1] * 10)
    b = np.array([1] * 4 + [0] * 6)
    t = mcnemar(y, a, b)
    assert (t["only_a_right"], t["only_b_right"]) == (6, 0)
    assert t["p"] == pytest.approx(2 * 0.5**6)


def test_corrected_ttest_is_more_conservative_than_plain():
    rng = np.random.default_rng(0)
    a = 0.9 + rng.normal(0, 0.02, 25)
    b = a - 0.01 + rng.normal(0, 0.01, 25)
    _, p = corrected_ttest(a, b, 0.2)
    from scipy.stats import ttest_rel
    assert p > ttest_rel(a, b).pvalue


def test_holm_adjusts_in_rank_order():
    adj = holm({"x": 0.01, "y": 0.04, "z": 0.5})
    assert adj["x"] == pytest.approx(0.03) and adj["y"] == pytest.approx(0.08) and adj["z"] == pytest.approx(0.5)


def test_bootstrap_ci_is_ordered():
    y = np.array([0] * 20 + [1] * 20)
    pred = y.copy()
    pred[:5] = 1
    lo, hi = bootstrap_ci(y, pred, n=200)
    assert 0 <= lo <= hi <= 1


def test_best_symbol_prefers_protein_coding_over_mirna():
    hits = [{"symbol": "MIR6787", "type_of_gene": "ncRNA"}, {"symbol": "SLC16A3", "type_of_gene": "protein-coding"}]
    assert _best_symbol(hits) == "SLC16A3"
    assert _best_symbol([]) == ""


def test_predict_roundtrip_and_missing_probes(tmp_path):
    d = _data()
    pipe, _ = build("logreg", variance_top_k=100, k_grid=[10])
    pipe.fit(d.X.to_numpy(), d.y.to_numpy())
    meta = {"probes": list(d.X.columns), "sklearn_version": sklearn.__version__}
    joblib.dump({"pipeline": pipe, "meta": meta}, tmp_path / "m.joblib")
    d.X.iloc[:5].to_csv(tmp_path / "new.csv")
    out = predict(tmp_path / "m.joblib", tmp_path / "new.csv")
    assert list(out.index) == list(d.X.index[:5]) and "confidence" in out
    d.X.iloc[:5, :-1].to_csv(tmp_path / "bad.csv")
    with pytest.raises(ValueError, match="missing"):
        predict(tmp_path / "m.joblib", tmp_path / "bad.csv")
