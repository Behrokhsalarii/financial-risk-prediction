"""Data acquisition, integrity checks, data-quality rules and leakage-free splitting.

Design rules
------------
* Only *row-wise deterministic* rules are applied before splitting (dropping impossible
  ages, flagging sentinel codes). Anything that learns from data (medians, quantile caps,
  bins, WoE) lives inside a fitted transformer and is fitted on TRAIN only.
* The raw file is never committed; `download()` fetches it and verifies SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from creditrisk.config import ROOT, load_base

ARFF_URL = "https://www.openml.org/data/v1/download/22116561/Give-Me-Some-Credit.arff"
RAW_DIR = ROOT / "data" / "raw"
ARFF_PATH = RAW_DIR / "Give-Me-Some-Credit.arff"
CSV_PATH = RAW_DIR / "cs-training.csv"

ID_LIKE = ["Unnamed: 0"]
LATE_COLS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(force: bool = False) -> Path:
    """Download the OpenML mirror of the Kaggle 'Give Me Some Credit' data and convert to CSV."""
    cfg = load_base()["data"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if force or not ARFF_PATH.exists():
        urllib.request.urlretrieve(ARFF_URL, ARFF_PATH)  # noqa: S310 - fixed https URL
    digest = sha256_file(ARFF_PATH)
    if digest != cfg["sha256"]:
        raise RuntimeError(f"SHA-256 mismatch for {ARFF_PATH}: got {digest}")
    if force or not CSV_PATH.exists():
        arff_to_csv(ARFF_PATH, CSV_PATH)
    manifest = {
        "arff_url": ARFF_URL,
        "arff_sha256": digest,
        "csv_sha256": sha256_file(CSV_PATH),
        "csv_rows": int(sum(1 for _ in CSV_PATH.open("rb")) - 1),
    }
    (RAW_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return CSV_PATH


def arff_to_csv(arff: Path, csv: Path) -> None:
    from scipy.io import arff as scipy_arff

    data, _meta = scipy_arff.loadarff(str(arff))
    df = pd.DataFrame(data)
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].str.decode("utf-8")
    df.insert(0, "Unnamed: 0", np.arange(1, len(df) + 1))
    df.to_csv(csv, index=False)


def load_raw(path: Path | None = None) -> pd.DataFrame:
    path = path or CSV_PATH
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `make data` (or `creditrisk download`).")
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in ID_LIKE if c in df.columns])
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Row-wise, data-independent cleaning. Returns cleaned frame and an audit log.

    Nothing here estimates a statistic from the data, so applying it before the split
    cannot leak information between partitions.
    """
    cfg = load_base()["data"]
    log: dict[str, Any] = {"rows_in": int(len(df))}
    out = df.copy()

    # R1: age must be a positive integer. One row with age=0 exists in the public file.
    bad_age = out["age"] < cfg["min_age"]
    log["dropped_age_below_min"] = int(bad_age.sum())
    out = out.loc[~bad_age].copy()

    # R2: sentinel codes 96/98 in late-payment counts are reporting codes, not counts.
    sentinel_mask = out[LATE_COLS].isin(cfg["sentinel_codes"]).any(axis=1)
    log["rows_with_sentinel_codes"] = int(sentinel_mask.sum())
    out["SentinelFlag"] = sentinel_mask.astype(int)
    for col in LATE_COLS:
        out.loc[out[col].isin(cfg["sentinel_codes"]), col] = np.nan

    # R3: utilisation is a share of limit in [0, 1]. Values above 1 are flagged then capped.
    util = "RevolvingUtilizationOfUnsecuredLines"
    over = out[util] > cfg["utilization_cap"]
    log["utilization_over_1"] = int(over.sum())
    out["UtilizationOver1Flag"] = over.astype(int)
    out[util] = out[util].clip(upper=cfg["utilization_cap"])

    # R4: explicit missingness indicators (missingness itself is predictive here).
    out["MonthlyIncome_missing"] = out["MonthlyIncome"].isna().astype(int)
    out["NumberOfDependents_missing"] = out["NumberOfDependents"].isna().astype(int)

    log["rows_out"] = int(len(out))
    return out.reset_index(drop=True), log


FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
    "MonthlyIncome_missing",
    "NumberOfDependents_missing",
    "SentinelFlag",
    "UtilizationOver1Flag",
]
# Deliberately excluded: TotalPastDue (sum of three collinear late counts, audit F-16).

# `age` is a protected characteristic under ECOA / Regulation B (applicants aged 62+).
# Deployed models NEVER receive age as an input. Age is used only (a) as a monitoring
# attribute for approval-rate disparity and (b) in a benchmark ablation that measures the
# predictive cost of excluding it. Legal review is still required before production use.
PROTECTED = ["age"]
MODEL_FEATURES = [f for f in FEATURES if f not in PROTECTED]
# The scorecard already encodes missingness inside its 'missing' bin and sentinel rows
# are exactly the rows where the late-count columns are missing. Redundant indicators are
# dropped from the scorecard to avoid double-counting (audit F-16 type issue). GBMs keep them.
REDUNDANT_FOR_SCORECARD = ["MonthlyIncome_missing", "NumberOfDependents_missing", "SentinelFlag"]
SCORECARD_FEATURES = [f for f in MODEL_FEATURES if f not in REDUNDANT_FOR_SCORECARD]


def split(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 60/20/20 train/validation/test split."""
    from sklearn.model_selection import train_test_split

    cfg = load_base()["split"]
    target = load_base()["data"]["target"]
    train_val, test = train_test_split(df, test_size=cfg["test_size"], stratify=df[target], random_state=seed)
    val_frac_of_trainval = cfg["validation_size"] / (1 - cfg["test_size"])
    train, val = train_test_split(
        train_val, test_size=val_frac_of_trainval, stratify=train_val[target], random_state=seed
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def prepare(
    path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    seed = load_base()["seed"]
    raw = load_raw(path)
    cleaned, log = clean(raw)
    train, val, test = split(cleaned, seed)
    log.update({"rows_train": len(train), "rows_validation": len(val), "rows_test": len(test)})
    return train, val, test, log
