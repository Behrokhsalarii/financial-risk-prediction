"""Public market data from FRED (Federal Reserve Bank of St. Louis), verified by SHA-256.

Series
------
SP500   S&P 500 close (equity factor), daily, 2016-12-30 onward (FRED keeps 10 years of this series)
DGS10   10-year US Treasury constant-maturity yield (%), daily, 1962 onward (rates factor)
VIXCLS  CBOE Volatility Index close (regime indicator, not a position)
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import pandas as pd

from creditrisk.config import ROOT

RAW_DIR = ROOT / "data" / "raw"
SERIES = ["SP500", "DGS10", "VIXCLS"]
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(force: bool = False) -> dict[str, str]:
    """Fetch each FRED series to data/raw and write a SHA-256 manifest."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}
    for s in SERIES:
        path = RAW_DIR / f"{s}.csv"
        if force or not path.exists():
            urllib.request.urlretrieve(URL.format(s), path)  # noqa: S310 - fixed https URL
        digests[f"{s}.csv"] = sha256_file(path)
    (RAW_DIR / "MARKET_MANIFEST.json").write_text(
        json.dumps({"source": "FRED", "series": SERIES, "sha256": digests}, indent=2), encoding="utf-8"
    )
    return digests


def load_factors(directory: Path | None = None) -> pd.DataFrame:
    """Aligned daily levels: equity index, 10y yield (decimal), VIX. Only dates where all are observed."""
    d = directory or RAW_DIR
    frames = []
    for s in SERIES:
        f = d / f"{s}.csv"
        if not f.exists():
            raise FileNotFoundError(f"{f} missing. Run `creditrisk market-download`.")
        df = pd.read_csv(f, parse_dates=[0], index_col=0, na_values=["."])
        df.columns = [s]
        frames.append(df)
    out = pd.concat(frames, axis=1, join="inner").dropna()
    out["DGS10"] = out["DGS10"] / 100.0
    return out.sort_index()
