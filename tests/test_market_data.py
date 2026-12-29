from __future__ import annotations

import pandas as pd

from marketrisk.data import SERIES, load_factors


def test_loader_aligns_and_converts_yield_to_decimal(tmp_path):
    idx = pd.bdate_range("2020-01-01", periods=5)
    for s, vals in {
        "SP500": [100, 101, 102, 103, 104],
        "DGS10": [1.5, 1.6, ".", 1.7, 1.8],
        "VIXCLS": [15, 16, 17, 18, 19],
    }.items():
        pd.DataFrame({"observation_date": idx, s: vals}).to_csv(tmp_path / f"{s}.csv", index=False)
    f = load_factors(tmp_path)
    assert len(f) == 4  # the '.' missing yield drops that date from the joint sample
    assert abs(f["DGS10"].iloc[0] - 0.015) < 1e-12
    assert list(f.columns) == SERIES
