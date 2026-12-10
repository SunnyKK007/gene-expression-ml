"""Stable gene signatures and probe-to-gene mapping.

Stability selection: refit the gene-selection + logistic-regression pipeline on many
stratified 80% subsamples (whole patients only) with a fixed number of genes, and count how
often each probe is chosen. Probes chosen in at least 80% of subsamples form the signature,
ranked by selection frequency and then by mean absolute coefficient. A fixed k matters:
with a tuned k the "stable" set would mostly reflect which k won in each fold.

Selection here is the univariate ANOVA F-test, so the signature describes genes that differ
between classes, not a causal or minimal set.
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import PATHS, Config
from .data import Data

SYMBOL_CACHE = PATHS.root / "data" / "probe_symbols.json"


def stability(d: Data, cfg: Config, threshold: float = 0.8) -> list[dict]:
    X, y, g = d.X.to_numpy(), d.y.to_numpy(), d.groups.to_numpy()
    freq: dict[int, int] = defaultdict(int)
    coef: dict[int, list[float]] = defaultdict(list)
    n = cfg.stability_resamples
    for i in range(n):
        # keep 4 of 5 group-stratified folds = an 80% subsample of whole patients
        split = StratifiedGroupKFold(5, shuffle=True, random_state=cfg.seed + i)
        train, _ = next(split.split(X, y, g))
        pipe = Pipeline([("scale", StandardScaler()), ("select", SelectKBest(f_classif, k=cfg.stability_k)),
                         ("clf", LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))])
        pipe.fit(X[train], y[train])
        idx = np.flatnonzero(pipe.named_steps["select"].get_support())
        w = np.abs(pipe.named_steps["clf"].coef_).max(axis=0)
        for j, col in enumerate(idx):
            freq[col] += 1
            coef[col].append(float(w[j]))
    rows = [{"probe": d.X.columns[c], "frequency": freq[c] / n, "mean_abs_coef": float(np.mean(coef[c]))}
            for c in freq if freq[c] / n >= threshold]
    rows.sort(key=lambda r: (-r["frequency"], -r["mean_abs_coef"]))
    symbols = probe_symbols([r["probe"] for r in rows])
    for r in rows:
        r["gene"] = symbols.get(r["probe"], "")
    return rows


def _best_symbol(hits: list[dict]) -> str:
    """Prefer protein-coding genes; probes inside host genes often also hit an intronic miRNA."""
    def rank(h):
        sym = h.get("symbol", "")
        return (h.get("type_of_gene") != "protein-coding", sym.startswith("MIR"), sym.startswith("LOC"), sym)
    hits = [h for h in hits if h.get("symbol")]
    return sorted(hits, key=rank)[0]["symbol"] if hits else ""


def probe_symbols(probes: list[str]) -> dict[str, str]:
    """Map Affymetrix probe IDs to gene symbols with MyGene.info (cached in data/)."""
    import requests

    cache = json.loads(SYMBOL_CACHE.read_text()) if SYMBOL_CACHE.exists() else {}
    todo = [p for p in dict.fromkeys(probes) if p not in cache]
    for i in range(0, len(todo), 500):
        batch = todo[i : i + 500]
        r = requests.post(
            "https://mygene.info/v3/query",
            data={"q": ",".join(batch), "scopes": "reporter", "fields": "symbol,type_of_gene",
                  "species": "human"},
            timeout=60,
        )
        r.raise_for_status()
        hits = defaultdict(list)
        for h in r.json():
            hits[h["query"]].append(h)
        for p in batch:
            cache[p] = _best_symbol(hits.get(p, []))
    SYMBOL_CACHE.write_text(json.dumps(dict(sorted(cache.items())), indent=0) + "\n")
    return {p: cache[p] for p in probes if cache.get(p)}
