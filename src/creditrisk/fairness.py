"""Approval-rate disparity monitoring for the protected attribute age (applicants 62+)."""

from __future__ import annotations

import numpy as np
import pandas as pd

ECOA_AGE_THRESHOLD = 62  # Regulation B protects applicants aged 62 or older.


def disparate_impact_ratio(approved: np.ndarray, protected: np.ndarray) -> dict[str, float]:
    """DIR = approval rate(protected) / approval rate(reference). The 'four-fifths' rule
    flags DIR < 0.8 as a warning requiring justification; it is a screening heuristic only."""
    rate_p = float(approved[protected].mean())
    rate_r = float(approved[~protected].mean())
    return {
        "approval_rate_protected": rate_p,
        "approval_rate_reference": rate_r,
        "dir": rate_p / rate_r if rate_r > 0 else float("nan"),
    }


def age_band_table(age: np.ndarray, approved: np.ndarray, y: np.ndarray, pd_hat: np.ndarray) -> pd.DataFrame:
    bands = pd.cut(
        age,
        [0, 25, 35, 45, 55, 65, 200],
        right=False,
        labels=["<25", "25-34", "35-44", "45-54", "55-64", "65+"],
    )
    df = pd.DataFrame({"band": bands, "approved": approved, "default": y, "pd": pd_hat})
    out = (
        df.groupby("band", observed=True)
        .agg(
            n=("approved", "size"),
            approval_rate=("approved", "mean"),
            observed_default_rate=("default", "mean"),
            mean_predicted_pd=("pd", "mean"),
        )
        .reset_index()
    )
    out["band"] = out["band"].astype(str)
    return out


def matched_risk_gap(age: np.ndarray, approved: np.ndarray, pd_hat: np.ndarray, n_groups: int = 10) -> dict[str, float]:
    """Within PD deciles, compare approval rates of protected vs reference applicants.
    With a PD-threshold policy, the gap should be ~0 inside each decile; a large gap would
    indicate the policy uses something other than PD."""
    protected = age >= ECOA_AGE_THRESHOLD
    dec = pd.qcut(pd_hat, n_groups, labels=False, duplicates="drop")
    gaps = []
    for g in np.unique(dec):
        m = dec == g
        if protected[m].sum() > 30 and (~protected[m]).sum() > 30:
            gaps.append(approved[m & protected].mean() - approved[m & ~protected].mean())
    return {
        "mean_within_decile_approval_gap": float(np.mean(gaps)) if gaps else float("nan"),
        "max_abs_within_decile_gap": float(np.max(np.abs(gaps))) if gaps else float("nan"),
        "deciles_used": len(gaps),
    }
