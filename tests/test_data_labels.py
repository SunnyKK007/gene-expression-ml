"""Checks on the committed label tables. Skipped when the data folder is not present."""

import pandas as pd
import pytest

from gexml.config import PATHS
from gexml.labels import cumida_canonical

RENAL = PATHS.labels / "Renal_GSE53757.csv"
LEUK = PATHS.labels / "Leukemia_GSE28497.csv"


@pytest.mark.skipif(not RENAL.exists(), reason="label tables not built")
def test_renal_each_patient_has_one_tumour_and_one_normal():
    t = pd.read_csv(RENAL, dtype=str)
    t = t[t["exclude"] == "0"]
    pairs = t.groupby("group")["label"].apply(lambda s: sorted(s))
    complete = pairs[pairs.map(len) == 2]
    assert len(complete) >= 69
    assert all(p == ["ccRCC", "normal"] for p in complete)


@pytest.mark.skipif(not RENAL.exists(), reason="label tables not built")
def test_renal_shift_corrections_are_the_documented_block():
    t = pd.read_csv(RENAL, dtype={"sample": str})
    changed = t[t["label"] != t["cumida_label"].map(cumida_canonical)]["sample"].astype(int)
    assert sorted(changed) == list(range(93, 109))


@pytest.mark.skipif(not LEUK.exists(), reason="label tables not built")
def test_leukemia_t_all_is_not_a_b_cell_class():
    t = pd.read_csv(LEUK)
    assert "T-ALL" in set(t["label"]) and not any(t["label"].str.contains("B-CELL"))
    assert (t["label"] == "Ph+ (BCR-ABL1)").sum() == 16
