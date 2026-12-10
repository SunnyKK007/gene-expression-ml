"""Download and prepare CuMiDa microarray datasets.

CuMiDa (Feltes et al., 2019) is a curated collection of cancer microarray datasets from
NCBI GEO, already normalised (log2 RMA). Each CSV has one row per sample: `samples`,
`type` (CuMiDa's class label) and one column per Affymetrix probe.

`prepare` keeps the 5,000 probes with the highest variance across all samples. This is a
label-free, unsupervised filter applied to all samples (including future test folds), so it
is transductive. We checked its effect: the top-2,000 probes chosen on each training fold
inside the pipeline are a subset of this global top-5,000 in 58 of 60 folds, and moving the
filter inside the folds changes balanced accuracy by 0.000 on all four datasets.
Supervised feature selection always happens inside each training fold.

Labels are not taken blindly from CuMiDa: see labels.py.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import PATHS
from .labels import build_label_table, cumida_canonical, label_table

log = logging.getLogger(__name__)
BASE_URL = "https://sbcb.inf.ufrgs.br/data/cumida/Genes"
TOP_VARIANCE = 5000


@dataclass(frozen=True)
class Dataset:
    name: str
    tissue: str
    gse: str
    # Accuracy shown on the CuMiDa website for its own protocol and labels (indicative only).
    published: dict[str, float]
    # For external cohorts: reuse the probe set of this training dataset.
    probes_from: str | None = None

    @property
    def url(self) -> str:
        return f"{BASE_URL}/{self.tissue}/{self.gse}/{self.name}.csv"


DATASETS: dict[str, Dataset] = {
    d.name: d
    for d in [
        Dataset("Brain_GSE50161", "Brain", "GSE50161", {"svm": 0.95, "rf": 0.91, "knn": 0.87}),
        Dataset("Leukemia_GSE28497", "Leukemia", "GSE28497", {"svm": 0.88, "rf": 0.79, "knn": 0.70}),
        Dataset("Breast_GSE45827", "Breast", "GSE45827", {"svm": 0.94, "rf": 0.95, "knn": 0.80}),
        Dataset("Renal_GSE53757", "Renal", "GSE53757", {"svm": 0.83, "rf": 0.85, "knn": 0.79}),
        Dataset("Renal_GSE66270", "Renal", "GSE66270", {}, probes_from="Renal_GSE53757"),
    ]
}


@dataclass
class Data:
    """Expression matrix with the labels and patient groups used for modelling."""

    name: str
    X: pd.DataFrame
    y: pd.Series
    groups: pd.Series


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest() -> dict:
    return json.loads(PATHS.manifest.read_text()) if PATHS.manifest.exists() else {}


def download(name: str, retries: int = 3):
    """Download one raw CSV into data/raw and check it against the manifest checksum."""
    import requests

    ds = DATASETS[name]
    PATHS.raw.mkdir(parents=True, exist_ok=True)
    out = PATHS.raw / f"{name}.csv"
    if not out.exists():
        tmp = out.with_suffix(".part")
        for attempt in range(1, retries + 1):
            try:
                with requests.get(ds.url, stream=True, timeout=60) as r:
                    r.raise_for_status()
                    with tmp.open("wb") as f:
                        for chunk in r.iter_content(1 << 20):
                            f.write(chunk)
                tmp.rename(out)
                break
            except requests.RequestException as e:
                tmp.unlink(missing_ok=True)
                if attempt == retries:
                    raise
                log.warning("download %s failed (%s), retry %d", name, e, attempt)
                time.sleep(2 * attempt)
    expected = _manifest().get(name, {}).get("raw_sha256")
    if expected and sha256(out) != expected:
        raise ValueError(f"{out} does not match the checksum in {PATHS.manifest}")
    return out


def _read_raw(path) -> tuple[pd.DataFrame, pd.Series]:
    header = pd.read_csv(path, nrows=0).columns
    probes = [c for c in header if c not in ("samples", "type")]
    df = pd.read_csv(path, dtype={c: np.float32 for c in probes})
    X = df[probes]
    X.index = df["samples"].astype(str)
    y = df["type"].astype(str)
    y.index = X.index
    return X, y


def prepare(name: str, top: int = TOP_VARIANCE):
    """Keep the `top` highest-variance probes (label-free), build the label table, save parquet."""
    ds = DATASETS[name]
    raw = PATHS.raw / f"{name}.csv"
    X, y = _read_raw(raw)
    X = X.loc[:, X.notna().all()]
    if ds.probes_from:
        keep = pd.read_parquet(PATHS.processed / f"{ds.probes_from}.parquet").columns.drop("type")
        missing = keep.difference(X.columns)
        if len(missing):
            raise ValueError(f"{name} lacks {len(missing)} probes used by {ds.probes_from}")
    else:
        keep = X.var(axis=0).nlargest(top).index
    out_df = X[keep].copy()
    out_df.insert(0, "type", y)
    PATHS.processed.mkdir(parents=True, exist_ok=True)
    out = PATHS.processed / f"{name}.parquet"
    out_df.to_parquet(out, compression="zstd")
    labels = build_label_table(name, y)

    manifest = _manifest()
    manifest[name] = {
        "source": ds.url,
        "raw_sha256": sha256(raw),
        "processed_sha256": sha256(out),
        "samples": int(len(out_df)),
        "probes_in_raw": int(X.shape[1]),
        "probes_kept": int(len(keep)),
        "labels_changed_from_cumida": int((labels["label"] != labels["cumida_label"].map(cumida_canonical)).sum()),
        "excluded": int(labels["exclude"].sum()),
        "classes": {k: int(v) for k, v in labels.loc[labels.exclude == 0, "label"].value_counts().sort_index().items()},
    }
    PATHS.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    return out


def load(name: str, include_excluded: bool = False) -> Data:
    p = PATHS.processed / f"{name}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run `gexml download` and `gexml prepare` first")
    df = pd.read_parquet(p)
    df.index = df.index.astype(str)
    df = df.drop(columns="type").astype(np.float32)
    lab = label_table(name).set_index("sample")
    if not include_excluded:
        lab = lab[lab["exclude"] == 0]
    if not lab.index.isin(df.index).all():
        raise ValueError(f"label table for {name} names samples missing from the data")
    X = df.loc[lab.index]
    return Data(name, X, lab["label"].astype(str), lab["group"].astype(str))
