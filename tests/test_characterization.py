"""Frozen numbers of the mineral, hpxeos and thermobaro pipelines.

The refactor of the formula pipeline must not change any of them. Regenerate the
snapshot only on purpose: ``uv run python scripts/make_characterization.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from characterization import compute_all, load_snapshot, to_long


@pytest.fixture(scope="module")
def current() -> pd.DataFrame:
    return to_long(compute_all())


def test_snapshot_matches(current: pd.DataFrame) -> None:
    saved = load_snapshot()
    assert set(saved["key"]) == set(current["key"]), "set of frozen results changed"
    cur = current.astype({"row": str, "col": str, "value": str})
    merged = saved.merge(
        cur,
        on=["key", "row", "col"],
        how="outer",
        suffixes=("_s", "_c"),
        indicator=True,
    )
    assert (merged["_merge"] == "both").all(), merged[merged["_merge"] != "both"].head(
        10
    )
    a = pd.to_numeric(merged["value_s"], errors="coerce")
    b = pd.to_numeric(merged["value_c"], errors="coerce")
    numeric = a.notna() | b.notna()
    assert np.allclose(a[numeric], b[numeric], atol=1e-8, rtol=1e-8, equal_nan=True)
    sv, cv = (
        merged["value_s"].replace("nan", np.nan),
        merged["value_c"].replace("nan", np.nan),
    )
    text = ~numeric & (sv.notna() | cv.notna())
    assert (sv[text] == cv[text]).all()
