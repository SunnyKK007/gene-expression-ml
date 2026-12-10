"""Sample labels and patient groups, taken from the original GEO records where CuMiDa's are wrong.

Why: a data audit (see results/RESULTS.md, "Label audit") found that CuMiDa's copy of
GSE53757 dropped one array (GSM1300092) and then shifted the tumour/normal labels by one
position, so 16 samples carry the wrong label. GEO, the original submission, is the source
of truth here. CuMiDa's labels are kept next to the GEO ones so every change is visible.

Each dataset gets a table in data/labels/<name>.csv with columns:
    sample        CuMiDa sample id (row index of the processed parquet)
    label         label used for modelling
    group         patient id; samples from one patient never sit in both train and test
    cumida_label  CuMiDa's original label
    exclude       1 if the sample is left out of modelling (reason in `note`)
    note          free text
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .config import PATHS

GEO_URL = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}&targ=gsm&form=text&view=brief"

# GSE53757 pair HKT 28 (GSM1300204 "28N", GSM1300205 "28T"): every tumour and normal-kidney
# marker contradicts the GEO label, which points to a swap at submission. We do not relabel
# it; we leave both samples out and report it.
RENAL_SUSPECTED_SWAP = {"204", "205"}

LEUKEMIA_GEO_CLASSES = {
    "1_Hyperdiploid": "Hyperdiploid",
    "2_TCF3-PBX1": "TCF3-PBX1",
    "3_ETV6_RUNX1": "ETV6-RUNX1",
    "4_MLL": "MLL",
    "5_Ph": "Ph+ (BCR-ABL1)",
    "6_Hypo": "Hypodiploid",
    "7_Other": "B-other",
    "8_T-ALL": "T-ALL",
}


# CuMiDa class names translated to ours, so that only real disagreements count as changes.
CUMIDA_NAMES = {
    "Clear_Cell_Renal_Cell_Carcinoma": "ccRCC",
    "B-CELL_ALL": "B-other",  # CuMiDa also puts the 16 Ph+ cases here
    "B-CELL_ALL_ETV6-RUNX1": "ETV6-RUNX1",
    "B-CELL_ALL_HYPERDIP": "Hyperdiploid",
    "B-CELL_ALL_HYPO": "Hypodiploid",
    "B-CELL_ALL_MLL": "MLL",
    "B-CELL_ALL_T-ALL": "T-ALL",  # T-ALL is not a B-cell leukaemia; CuMiDa's prefix is wrong
    "B-CELL_ALL_TCF3-PBX1": "TCF3-PBX1",
}


def cumida_canonical(label: str) -> str:
    return CUMIDA_NAMES.get(label, label)


def geo_samples(gse: str, cache_dir: Path | None = None) -> pd.DataFrame:
    """GEO sample sheet as a table: gsm, title and one column per characteristic."""
    cache_dir = cache_dir or PATHS.geo
    cache = cache_dir / f"{gse}.tsv"
    if cache.exists():
        return pd.read_csv(cache, sep="\t", dtype=str).fillna("")
    import requests

    text = requests.get(GEO_URL.format(gse=gse), timeout=60).text
    rows, cur = [], None
    for line in text.splitlines():
        if line.startswith("^SAMPLE = "):
            cur = {"gsm": line.split(" = ", 1)[1].strip()}
            rows.append(cur)
        elif cur is not None and line.startswith("!Sample_title = "):
            cur["title"] = line.split(" = ", 1)[1].strip()
        elif cur is not None and line.startswith("!Sample_characteristics_ch1 = "):
            kv = line.split(" = ", 1)[1]
            if ": " in kv:
                k, v = kv.split(": ", 1)
                cur[k.strip().lower().replace(" ", "_")] = v.strip()
    if not rows:
        raise RuntimeError(f"no samples parsed from GEO for {gse}")
    df = pd.DataFrame(rows).fillna("")
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, sep="\t", index=False)
    return df


def _renal_gse53757(samples: pd.Index, cumida: pd.Series) -> pd.DataFrame:
    geo = geo_samples("GSE53757").set_index("gsm")
    rows = []
    for s in samples:
        rec = geo.loc[f"GSM1300{int(s):03d}"]
        label = "ccRCC" if "carcinoma" in rec["tissue"] else "normal"
        excl = s in RENAL_SUSPECTED_SWAP
        note = []
        if label != cumida_canonical(cumida[s]):
            note.append("CuMiDa label shifted after dropped GSM1300092; GEO label used")
        if excl:
            note.append("suspected tumour/normal swap in GEO (pair HKT 28); excluded")
        rows.append({
            "sample": s, "label": label,
            # arrays come in consecutive pairs (even = tumour, odd = matched normal), confirmed
            # by sex-chromosome genes agreeing within all 71 complete pairs
            "group": f"patient_{int(s) // 2}",
            "cumida_label": cumida[s], "exclude": int(excl), "note": "; ".join(note),
            "stage": rec.get("tumor_stage", ""),
        })
    return pd.DataFrame(rows)


def _renal_gse66270(samples: pd.Index, cumida: pd.Series) -> pd.DataFrame:
    geo = geo_samples("GSE66270").set_index("gsm")
    rows = []
    for s in samples:
        rec = geo.loc[f"GSM1618{int(s):03d}"]
        label = "ccRCC" if rec["tissue"].lower() == "ccrcc" else "normal"
        patient = re.search(r"patient (\d+)", rec["title"])
        rows.append({"sample": s, "label": label,
                     "group": f"patient_{patient.group(1) if patient else s}",
                     "cumida_label": cumida[s], "exclude": 0, "note": ""})
    return pd.DataFrame(rows)


def _leukemia_gse28497(samples: pd.Index, cumida: pd.Series) -> pd.DataFrame:
    geo = geo_samples("GSE28497").set_index("gsm")
    rows = []
    for s in samples:
        rec = geo.loc[s.split(".")[0]]
        label = LEUKEMIA_GEO_CLASSES[rec["subtype"]]
        # CuMiDa merges Ph+ into "B-CELL_ALL" and names T-ALL "B-CELL_ALL_T-ALL"; GEO keeps them apart
        same = cumida_canonical(cumida[s]) == label
        rows.append({"sample": s, "label": label, "group": s, "cumida_label": cumida[s], "exclude": 0,
                     "note": "" if same else "CuMiDa label differs from GEO subtype; GEO used"})
    return pd.DataFrame(rows)


def _cumida_as_is(samples: pd.Index, cumida: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({"sample": samples, "label": cumida.values, "group": samples,
                         "cumida_label": cumida.values, "exclude": 0, "note": ""})


BUILDERS = {
    "Renal_GSE53757": _renal_gse53757,
    "Renal_GSE66270": _renal_gse66270,
    "Leukemia_GSE28497": _leukemia_gse28497,
}


def build_label_table(name: str, cumida: pd.Series) -> pd.DataFrame:
    table = BUILDERS.get(name, _cumida_as_is)(cumida.index, cumida)
    PATHS.labels.mkdir(parents=True, exist_ok=True)
    table.to_csv(PATHS.labels / f"{name}.csv", index=False)
    return table


def label_table(name: str) -> pd.DataFrame:
    p = PATHS.labels / f"{name}.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run `gexml prepare --datasets {name}` first")
    return pd.read_csv(p, dtype={"sample": str, "group": str}).fillna("")
