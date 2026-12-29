from __future__ import annotations

import numpy as np

from creditrisk.data import MODEL_FEATURES, PROTECTED, clean, split


def test_age_zero_row_is_dropped(synth):
    df = synth.copy()
    df.loc[0, "age"] = 0
    out, log = clean(df)
    assert log["dropped_age_below_min"] == 1
    assert (out["age"] >= 18).all()


def test_sentinel_codes_become_flagged_missing(synth):
    df = synth.copy()
    df.loc[3, "NumberOfTimes90DaysLate"] = 98
    df.loc[4, "NumberOfTime30-59DaysPastDueNotWorse"] = 96
    out, _ = clean(df)
    assert out.loc[3, "SentinelFlag"] == 1 and np.isnan(out.loc[3, "NumberOfTimes90DaysLate"])
    assert out.loc[4, "SentinelFlag"] == 1
    assert not out[["NumberOfTimes90DaysLate"]].isin([96, 98]).any().any()


def test_utilisation_is_flagged_and_capped(synth):
    df = synth.copy()
    df.loc[5, "RevolvingUtilizationOfUnsecuredLines"] = 50708.0
    out, _ = clean(df)
    assert out.loc[5, "UtilizationOver1Flag"] == 1
    assert out["RevolvingUtilizationOfUnsecuredLines"].max() <= 1.0


def test_missingness_indicators_match_nan(synth):
    out, _ = clean(synth)
    assert (out["MonthlyIncome_missing"] == out["MonthlyIncome"].isna()).all()
    assert (out["NumberOfDependents_missing"] == out["NumberOfDependents"].isna()).all()


def test_age_is_never_a_model_input():
    assert PROTECTED == ["age"]
    assert "age" not in MODEL_FEATURES


def test_no_collinear_total_or_leaky_feature():
    assert "TotalPastDue" not in MODEL_FEATURES
    assert "DebtToIncome" not in MODEL_FEATURES


def test_split_is_disjoint_and_stratified(synth):
    tr, va, te = split(synth, seed=1)
    assert len(tr) + len(va) + len(te) == len(synth)
    assert abs(len(te) / len(synth) - 0.2) < 0.01
    assert abs(len(va) / len(synth) - 0.2) < 0.01
    rates = [d["SeriousDlqin2yrs"].mean() for d in (tr, va, te)]
    assert max(rates) - min(rates) < 0.02
