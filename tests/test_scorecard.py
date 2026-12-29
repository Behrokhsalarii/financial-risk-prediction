from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from creditrisk.data import MODEL_FEATURES, clean, split
from creditrisk.scorecard import Scorecard, default_scorecard


@pytest.fixture(scope="module")
def fitted(synth):
    cleaned, _ = clean(synth)
    tr, va, te = split(cleaned, seed=4)
    sc = default_scorecard(MODEL_FEATURES).fit(tr, tr["SeriousDlqin2yrs"].to_numpy())
    return sc, tr, va, te


def test_points_are_additive(fitted):
    sc, _, _, te = fitted
    X = te[MODEL_FEATURES].iloc[:200]
    score = sc.score(X)
    recon = sc.intercept_points() + sc._points_matrix(X).sum(axis=1)
    np.testing.assert_allclose(score, recon)


def test_pdo_doubles_odds(fitted):
    sc, _, _, _ = fitted
    score_at = lambda odds: sc.offset + sc.factor * math.log(odds)  # noqa: E731
    assert score_at(2.0 * 7.0) - score_at(7.0) == pytest.approx(sc.pdo, rel=1e-12)


def test_base_score_at_base_odds(fitted):
    """At the portfolio base odds (good:bad) the score must equal base_score exactly."""
    sc, _, _, _ = fitted
    assert math.isclose(sc.offset + sc.factor * math.log(sc.base_odds), sc.base_score, rel_tol=1e-12)


def test_woe_sign_and_beta_direction(fitted):
    sc, _, _, _ = fitted
    j = sc.features.index("NumberOfTimes90DaysLate")
    assert sc.beta[j] < 0  # riskier (more late payments) must lower the score


def test_pd_in_unit_interval_and_monotone_in_late_count(fitted):
    sc, _, _, te = fitted
    base = te[MODEL_FEATURES].iloc[:300].copy()
    base["NumberOfTimes90DaysLate"] = 0.0
    worse = base.copy()
    worse["NumberOfTimes90DaysLate"] = 3.0
    p0, p1 = sc.predict_pd(base), sc.predict_pd(worse)
    assert ((p0 >= 0) & (p0 <= 1)).all()
    assert (p1 >= p0 - 1e-12).all()


def test_reason_codes_match_largest_deficit(fitted):
    sc, _, _, te = fitted
    X = te[MODEL_FEATURES].iloc[:50]
    codes = sc.reason_codes(X, k=3)
    assert len(codes) == 50
    for row in codes:
        losses = [c["points_lost"] for c in row]
        assert losses == sorted(losses, reverse=True)
        assert all(v > 0 for v in losses)


def test_serialisation_round_trip(fitted):
    sc, _, _, te = fitted
    sc2 = Scorecard.from_dict(sc.to_dict())
    X = te[MODEL_FEATURES].iloc[:500]
    np.testing.assert_allclose(sc.predict_pd(X), sc2.predict_pd(X))
    np.testing.assert_allclose(sc.score(X), sc2.score(X))


def test_missing_has_its_own_bin(fitted):
    sc, _, _, _ = fitted
    fb = sc.bins["MonthlyIncome"]
    assert fb.labels[-1] == "missing"
    X = pd.DataFrame([{f: np.nan if f == "MonthlyIncome" else 0.0 for f in MODEL_FEATURES}])
    assert np.isfinite(sc.predict_pd(X)[0])
