"""Tests for the market-risk engine: sign conventions, risk measures, backtests and capital rules."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import stats

from creditrisk.config import ROOT
from marketrisk import risk as R


def test_rates_up_is_a_loss_on_the_bond_leg():
    eq = np.zeros(3)
    dy = np.array([0.001, -0.001, 0.0])  # +10bp, -10bp, flat
    L = R.portfolio_losses(eq, dy, 0.0, 1.0, 7.0)
    assert L[0] > 0 and L[1] < 0 and L[2] == 0
    assert L[0] == pytest.approx(7.0 * 0.001)


def test_equity_drop_is_a_loss():
    L = R.portfolio_losses(np.array([-0.02]), np.array([0.0]), 0.6, 0.4, 7.0)
    assert L[0] == pytest.approx(0.012)


def test_hs_var_is_the_empirical_quantile():
    rng = np.random.default_rng(0)
    x = rng.normal(size=20000)
    assert R.hs_var(x, 0.99) == pytest.approx(stats.norm.ppf(0.99), abs=0.05)


def test_es_dominates_var_for_all_methods():
    rng = np.random.default_rng(1)
    w = rng.standard_t(4, size=500) * 0.01
    for alpha in (0.95, 0.975, 0.99):
        assert R.hs_es(w, alpha) >= R.hs_var(w, alpha)
        assert R.normal_es(0.01, alpha) >= R.normal_var(0.01, alpha)
        p = R.t_params(w)
        assert R.t_es(p, alpha) >= R.t_var(p, alpha)


def test_normal_var_closed_form():
    assert R.normal_var(0.01, 0.99) == pytest.approx(2.3263478740 * 0.01, rel=1e-6)


def test_ewma_recursion_converges_to_loss_magnitude_for_constant_losses():
    """EWMA runs on squared losses (zero-mean RiskMetrics). Constant |loss| = 0.01 -> sigma -> 0.01."""
    L = np.full(400, 0.01)
    s = R.ewma_sigma_path(L, 0.94, init_window=250)
    assert s[-1] == pytest.approx(0.01, abs=1e-6)
    assert s[251] < s[-1]  # starts from the (zero) init-window variance and rises


def test_ewma_responds_to_a_shock():
    L = np.zeros(400)
    L[300] = 0.05
    s = R.ewma_sigma_path(L, 0.94, init_window=250)
    assert s[301] == pytest.approx(np.sqrt(0.06) * 0.05)


def test_kupiec_accepts_correct_rate_and_rejects_double():
    rng = np.random.default_rng(2)
    ok = (rng.random(5000) < 0.01).astype(int)
    bad = (rng.random(5000) < 0.02).astype(int)
    assert R.kupiec_pof(ok, 0.99)["p_value"] > 0.01
    assert R.kupiec_pof(bad, 0.99)["p_value"] < 0.001


def test_christoffersen_detects_clustering():
    rng = np.random.default_rng(3)
    iid = (rng.random(20000) < 0.02).astype(int)
    clustered = np.zeros(20000, dtype=int)
    for start in rng.integers(0, 20000 - 10, 40):
        clustered[start : start + 5] = 1  # same count, bunched
    assert R.christoffersen_independence(iid)["p_value"] > 0.01
    assert R.christoffersen_independence(clustered)["p_value"] < 0.001


@pytest.mark.parametrize("x,zone", [(0, "green"), (4, "green"), (5, "yellow"), (9, "yellow"), (10, "red")])
def test_basel_zones(x, zone):
    assert R.basel_traffic_light(x)["zone"] == zone


def test_basel_plus_factors_match_the_standard_table():
    plus = {x: R.basel_traffic_light(x)["plus_factor"] for x in range(5, 10)}
    assert plus == {5: 0.40, 6: 0.50, 7: 0.65, 8: 0.75, 9: 0.85}


def test_block_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(4)
    b = (rng.random(1000) < 0.03).astype(int)
    lo, hi = R.block_bootstrap_rate(b, 20, 500, seed=0)
    assert lo <= b.mean() <= hi


def test_capital_rule_takes_the_larger_of_previous_and_multiplied_average():
    v = np.full(300, 0.01)  # constant 1-day VaR of 1%
    c = R.market_risk_capital(v, exceptions_250=0, portfolio_usd=1e6)
    ten = 0.01 * np.sqrt(10) * 1e6
    assert c.var_10d_usd == pytest.approx(ten)
    assert c.multiplier == 3.0
    assert c.capital_usd == pytest.approx(3.0 * ten)


def test_capital_multiplier_rises_in_yellow_zone():
    v = np.full(300, 0.01)
    c = R.market_risk_capital(v, exceptions_250=7, portfolio_usd=1e6)
    assert c.multiplier == pytest.approx(3.65)


def test_reported_market_metrics_are_internally_consistent():
    path = ROOT / "reports" / "market" / "metrics.json"
    if not path.exists():
        pytest.skip("run `creditrisk market-run` first")
    m = json.loads(path.read_text())
    for row in m["backtest"]:
        assert row["exceptions"] == pytest.approx(row["breach_rate"] * m["data"]["oos_days"], abs=1e-6)
        assert 0 <= row["kupiec_p"] <= 1 and 0 <= row["christoffersen_p"] <= 1
    assert m["data"]["oos_days"] == m["data"]["days"] - m["data"]["window"]
    h = m["headline"]
    assert h["var99_1d_usd_hs"] == pytest.approx(h["var99_1d_pct_hs"] / 100 * m["data"]["portfolio"]["portfolio_usd"])
    assert h["es975_1d_usd_hs"] >= 0
