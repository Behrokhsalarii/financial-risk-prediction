from __future__ import annotations

import numpy as np
import pytest

from creditrisk import metrics as M
from creditrisk.calibration import Platt
from creditrisk.fairness import disparate_impact_ratio, matched_risk_gap
from creditrisk.policy import breakeven_pd, evaluate_threshold, optimal_threshold
from creditrisk.stability import psi


def _calibrated_sample(n=60000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.beta(0.6, 8.0, n)
    y = (rng.random(n) < p).astype(int)
    return y, p


def test_breakeven_formula():
    assert breakeven_pd(1.0, 5.0) == pytest.approx(1 / 6)


def test_breakeven_is_near_optimal_profit_for_calibrated_pd():
    """The profit curve is flat near the optimum, so we test profit, not the exact argmax."""
    y, p = _calibrated_sample()
    opt = optimal_threshold(y, p, 1.0, 5.0)
    prof_opt = evaluate_threshold(y, p, opt, 1.0, 5.0)["profit_per_applicant"]
    prof_be = evaluate_threshold(y, p, breakeven_pd(1.0, 5.0), 1.0, 5.0)["profit_per_applicant"]
    assert prof_opt - prof_be < 0.005  # within 1% of max profit
    assert 0.10 < opt < 0.22


def test_naive_half_threshold_is_worse_than_breakeven():
    y, p = _calibrated_sample()
    a = evaluate_threshold(y, p, breakeven_pd(1.0, 5.0), 1.0, 5.0)["profit_per_applicant"]
    b = evaluate_threshold(y, p, 0.5, 1.0, 5.0)["profit_per_applicant"]
    assert a > b


def test_ece_zero_for_perfect_calibration_in_expectation():
    y, p = _calibrated_sample(n=400000)
    assert M.ece(y, p) < 0.005


def test_ece_detects_inflated_probabilities():
    y, p = _calibrated_sample()
    assert M.ece(y, np.clip(p * 4, 0, 0.999)) > 0.05


def test_ks_and_auc_on_perfect_separation():
    y = np.array([0] * 50 + [1] * 50)
    p = np.array([0.1] * 50 + [0.9] * 50)
    assert M.ks_statistic(y, p) == pytest.approx(1.0)
    assert M.summary(y, p)["auc"] == pytest.approx(1.0)


def test_platt_recovers_identity_on_calibrated_inputs():
    y, p = _calibrated_sample()
    pl = Platt().fit(p, y)
    assert pl.coef == pytest.approx(1.0, abs=0.15)


def test_psi_zero_for_identical_and_positive_for_shift():
    rng = np.random.default_rng(1)
    a = rng.normal(size=20000)
    assert psi(a, a) == pytest.approx(0.0, abs=1e-6)
    assert psi(a, a + 1.0) > 0.25


def test_dir_definition():
    approved = np.array([1, 1, 0, 1, 1, 1, 0, 0], dtype=bool)
    protected = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=bool)
    r = disparate_impact_ratio(approved, protected)
    assert r["approval_rate_protected"] == pytest.approx(0.75)
    assert r["approval_rate_reference"] == pytest.approx(0.5)
    assert r["dir"] == pytest.approx(1.5)


def test_matched_risk_runs():
    rng = np.random.default_rng(2)
    age = rng.integers(20, 90, 5000)
    pd_hat = rng.uniform(0, 0.4, 5000)
    approved = pd_hat < 0.1667
    out = matched_risk_gap(age, approved, pd_hat)
    assert out["deciles_used"] > 0
