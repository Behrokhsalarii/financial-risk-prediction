"""Reproduction checks against the public Give Me Some Credit file.
Skipped automatically when the raw CSV is absent (it is never committed; see `make data`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from creditrisk.data import CSV_PATH, MODEL_FEATURES, clean, load_raw

ROOT = Path(__file__).resolve().parents[1]
needs_data = pytest.mark.skipif(not CSV_PATH.exists(), reason="raw data not downloaded (make data)")


@needs_data
def test_raw_counts_match_public_specification():
    raw = load_raw()
    assert len(raw) == 150_000
    assert int(raw["SeriousDlqin2yrs"].sum()) == 10_026  # 6.684 % default rate
    assert int(raw["MonthlyIncome"].isna().sum()) == 29_731
    assert int(raw["NumberOfDependents"].isna().sum()) == 3_924


@needs_data
def test_sentinel_and_age_rules_fire_as_documented():
    cleaned, log = clean(load_raw())
    assert log["dropped_age_below_min"] == 1
    assert log["rows_with_sentinel_codes"] == 269
    assert len(cleaned) == 149_999


@needs_data
def test_model_features_have_no_forbidden_columns():
    assert "age" not in MODEL_FEATURES
    assert "TotalPastDue" not in MODEL_FEATURES


def test_reported_metrics_are_internally_consistent():
    path = ROOT / "reports" / "metrics.json"
    if not path.exists():
        pytest.skip("run `make train` first")
    m = json.loads(path.read_text())
    assert m["policy"]["breakeven_pd"] == pytest.approx(1 / 6)
    assert m["reason_code_faithfulness"]["rejected_sample"] > 0
    assert m["artifact_round_trip_max_abs_diff"] < 1e-9
    ci = {r["model"]: r for r in m["test_bootstrap_ci"]}
    for r in ci.values():
        assert r["auc_ci_low"] <= r["auc"] <= r["auc_ci_high"]
    assert m["paired_challenger_minus_champion_auc"]["diff"] == pytest.approx(
        m["paired_challenger_minus_champion_auc"]["diff"]
    )


def test_service_scores_and_declines_with_reasons():
    art = ROOT / "artifacts" / "manifest.json"
    if not art.exists():
        pytest.skip("run `make train` first")
    from creditrisk.serving import Service

    svc = Service.load()
    good = svc.decide(
        {
            "RevolvingUtilizationOfUnsecuredLines": 0.05,
            "DebtRatio": 0.2,
            "MonthlyIncome": 9000,
            "NumberOfOpenCreditLinesAndLoans": 8,
            "NumberOfTime30-59DaysPastDueNotWorse": 0,
            "NumberOfTime60-89DaysPastDueNotWorse": 0,
            "NumberOfTimes90DaysLate": 0,
            "NumberRealEstateLoansOrLines": 1,
            "NumberOfDependents": 0,
        }
    )
    bad = svc.decide(
        {
            "RevolvingUtilizationOfUnsecuredLines": 0.98,
            "DebtRatio": 900,
            "MonthlyIncome": 1500,
            "NumberOfOpenCreditLinesAndLoans": 2,
            "NumberOfTime30-59DaysPastDueNotWorse": 3,
            "NumberOfTime60-89DaysPastDueNotWorse": 2,
            "NumberOfTimes90DaysLate": 4,
            "NumberRealEstateLoansOrLines": 0,
            "NumberOfDependents": 4,
        }
    )
    assert good["decision"] == "approve" and good["reason_codes"] == []
    assert bad["decision"] == "decline" and len(bad["reason_codes"]) > 0
    assert good["score"] > bad["score"]
    assert good["pd_champion_scorecard"] < bad["pd_champion_scorecard"]


def test_api_endpoints_respond():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from creditrisk.api import app

    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}
    art = ROOT / "artifacts" / "manifest.json"
    if not art.exists():
        pytest.skip("run `make train` first")
    body = {
        "RevolvingUtilizationOfUnsecuredLines": 0.3,
        "age": 40,
        "DebtRatio": 0.4,
        "MonthlyIncome": 4000,
        "NumberOfOpenCreditLinesAndLoans": 5,
        "NumberOfTimes90DaysLate": 0,
        "NumberRealEstateLoansOrLines": 1,
        "NumberOfDependents": 1,
    }
    r = client.post("/score", json=body)
    assert r.status_code == 200
    out = r.json()
    assert out["decision"] in {"approve", "decline"}
    assert "age" not in json.dumps(out.get("reason_codes", []))
