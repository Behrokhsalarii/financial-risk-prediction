"""Value-at-Risk and Expected Shortfall engines, loss definition and backtesting.

Conventions
-----------
* Loss L_t is a POSITIVE number when the portfolio loses money, as a fraction of portfolio value.
* VaR_alpha is the alpha-quantile of the loss distribution (e.g. 99% VaR = 0.99 quantile of L).
* A breach (exception) on day t means L_t > VaR_t forecast from data up to t-1 only.

Methods
-------
* Historical simulation (HS): empirical quantile of the last W losses.
* Parametric normal with EWMA variance (RiskMetrics, lambda = 0.94).
* Parametric Student-t: MLE fit of location/scale/df on the last W losses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

EWMA_LAMBDA = 0.94


def portfolio_losses(
    equity_ret: np.ndarray, d_yield: np.ndarray, w_equity: float, w_bond: float, mod_duration: float
) -> np.ndarray:
    """Loss fraction per day for a long equity and long Treasury position.

    Bond return is approximated by -D * dy (duration only; convexity ignored, a stated limitation).
    """
    pnl = w_equity * equity_ret - w_bond * mod_duration * d_yield
    return -pnl


def hs_var(window: np.ndarray, alpha: float) -> float:
    return float(np.quantile(window, alpha))


def hs_es(window: np.ndarray, alpha: float) -> float:
    var = np.quantile(window, alpha)
    tail = window[window >= var]
    return float(tail.mean()) if len(tail) else float(var)


def ewma_sigma_path(losses: np.ndarray, lam: float = EWMA_LAMBDA, init_window: int = 250) -> np.ndarray:
    """Sigma_t (forecast for day t, using data to t-1) for every t, RiskMetrics recursion."""
    sig2 = np.empty(len(losses))
    sig2[:init_window] = np.var(losses[:init_window])
    for t in range(init_window, len(losses)):
        sig2[t] = lam * sig2[t - 1] + (1 - lam) * losses[t - 1] ** 2
    return np.sqrt(sig2)


def normal_var(sigma: float, alpha: float) -> float:
    return float(stats.norm.ppf(alpha) * sigma)


def normal_es(sigma: float, alpha: float) -> float:
    return float(sigma * stats.norm.pdf(stats.norm.ppf(alpha)) / (1 - alpha))


def t_params(window: np.ndarray) -> tuple[float, float, float]:
    """MLE of Student-t (df, loc, scale) on a window of losses. df floored at 2.1 so variance is finite."""
    df, loc, scale = stats.t.fit(window)
    return float(max(df, 2.1)), float(loc), float(scale)


def t_var(params: tuple[float, float, float], alpha: float) -> float:
    df, loc, scale = params
    return float(stats.t.ppf(alpha, df, loc=loc, scale=scale))


def t_es(params: tuple[float, float, float], alpha: float) -> float:
    """Closed-form Expected Shortfall of a location-scale Student-t."""
    df, loc, scale = params
    q = stats.t.ppf(alpha, df)
    return float(loc + scale * stats.t.pdf(q, df) / (1 - alpha) * (df + q * q) / (df - 1))


# ---------------------------------------------------------------- backtests


def kupiec_pof(breaches: np.ndarray, alpha: float) -> dict[str, float]:
    """Kupiec proportion-of-failures likelihood-ratio test (chi-square, 1 df)."""
    T = len(breaches)
    x = int(breaches.sum())
    p = 1 - alpha
    phat = x / T if T else 0.0

    def ll(q: float) -> float:
        if q <= 0 or q >= 1:
            return 0.0 if (x == 0 and q <= 0) or (x == T and q >= 1) else -np.inf
        return (T - x) * np.log(1 - q) + x * np.log(q)

    lr = -2 * (ll(p) - ll(phat))
    return {
        "exceptions": x,
        "expected": T * p,
        "observed_rate": phat,
        "lr": float(lr),
        "p_value": float(1 - stats.chi2.cdf(lr, 1)),
    }


def christoffersen_independence(breaches: np.ndarray) -> dict[str, float]:
    """Christoffersen test for independence of exceptions (first-order Markov)."""
    b = breaches.astype(int)
    n00 = n01 = n10 = n11 = 0
    for a, c in zip(b[:-1], b[1:], strict=False):
        if a == 0 and c == 0:
            n00 += 1
        elif a == 0 and c == 1:
            n01 += 1
        elif a == 1 and c == 0:
            n10 += 1
        else:
            n11 += 1
    n0 = n00 + n01
    n1 = n10 + n11
    pi = (n01 + n11) / max(n0 + n1, 1)
    pi01 = n01 / max(n0, 1)
    pi11 = n11 / max(n10 + n11, 1)

    def term(k: int, p: float) -> float:
        return 0.0 if k == 0 else k * np.log(max(p, 1e-300))

    ll_ind = term(n00 + n10, 1 - pi) + term(n01 + n11, pi)
    ll_dep = term(n00, 1 - pi01) + term(n01, pi01) + term(n10, 1 - pi11) + term(n11, pi11)
    lr = -2 * (ll_ind - ll_dep)
    lr = max(float(lr), 0.0)
    return {"lr_ind": lr, "p_value": float(1 - stats.chi2.cdf(lr, 1)), "p01": float(pi01), "p11": float(pi11)}


def basel_traffic_light(exceptions_last_250: int) -> dict[str, Any]:
    """Basel 99% / 250-day traffic light. Returns zone and add-on to multiplier (plus factor)."""
    table = {5: 0.40, 6: 0.50, 7: 0.65, 8: 0.75, 9: 0.85}
    if exceptions_last_250 <= 4:
        zone, plus = "green", 0.0
    elif exceptions_last_250 <= 9:
        zone, plus = "yellow", table[exceptions_last_250]
    else:
        zone, plus = "red", 1.0
    return {"zone": zone, "plus_factor": plus, "exceptions": exceptions_last_250}


def block_bootstrap_rate(
    breaches: np.ndarray, block: int, n_resamples: int, seed: int, ci: float = 0.95
) -> tuple[float, float]:
    """Circular block bootstrap CI for the breach rate (respects clustering of exceptions)."""
    rng = np.random.default_rng(seed)
    n = len(breaches)
    nb = int(np.ceil(n / block))
    rates = np.empty(n_resamples)
    for i in range(n_resamples):
        starts = rng.integers(0, n, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel() % n
        rates[i] = breaches[idx[:n]].mean()
    a = (1 - ci) / 2
    lo, hi = np.quantile(rates, [a, 1 - a])
    return float(lo), float(hi)


@dataclass
class CapitalResult:
    var_10d_usd: float
    avg_var_10d_60d_usd: float
    multiplier: float
    capital_usd: float


def market_risk_capital(var_1d_path: np.ndarray, exceptions_250: int, portfolio_usd: float) -> CapitalResult:
    """Internal-model-style capital: max(prev 10-day VaR, (3 + plus) * average 10-day VaR over 60 days).

    10-day VaR uses the square-root-of-time rule, which is a stated simplification.
    """
    tz = basel_traffic_light(exceptions_250)
    mult = 3.0 + float(tz["plus_factor"])
    v10 = var_1d_path * np.sqrt(10) * portfolio_usd
    prev = float(v10[-1])
    avg60 = float(v10[-60:].mean())
    return CapitalResult(
        var_10d_usd=prev, avg_var_10d_60d_usd=avg60, multiplier=mult, capital_usd=max(prev, mult * avg60)
    )
