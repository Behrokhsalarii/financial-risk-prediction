"""Market-risk run: out-of-sample VaR/ES forecasts, backtests, stress, limits and capital.

Protocol: at each day t, forecasts use only losses up to t-1 (rolling window). Nothing is tuned on the
backtest period; all parameters live in configs/market.yaml.
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd

from creditrisk.config import ROOT, load_yaml
from marketrisk import risk as R
from marketrisk.data import load_factors

REPORT_DIR = ROOT / "reports" / "market"


def run(verbose: bool = True) -> dict[str, Any]:
    t0 = time.time()
    cfg = load_yaml("market.yaml")
    say = print if verbose else (lambda *a, **k: None)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "figures").mkdir(exist_ok=True)
    (REPORT_DIR / "tables").mkdir(exist_ok=True)

    fac = load_factors()
    eq_ret = fac["SP500"].pct_change().to_numpy()
    d_y = fac["DGS10"].diff().to_numpy()
    losses_all = R.portfolio_losses(eq_ret, d_y, cfg["w_equity"], cfg["w_bond"], cfg["mod_duration_bond"])
    dates = fac.index
    valid = ~np.isnan(losses_all)
    dates, losses_all, vix = dates[valid], losses_all[valid], fac["VIXCLS"].to_numpy()[valid]
    W = int(cfg["window"])
    n = len(losses_all)
    say(f"[data] {dates[0].date()} -> {dates[-1].date()}  days={n}  OOS={n - W}")

    sigma_path = R.ewma_sigma_path(losses_all, cfg["ewma_lambda"], init_window=250)
    a_list = [float(a) for a in cfg["alphas_var"]]
    a_es = float(cfg["alpha_es"])
    rows: list[dict[str, Any]] = []
    for t in range(W, n):
        win = losses_all[t - W : t]
        tp = R.t_params(win)
        rec: dict[str, Any] = {
            "date": dates[t],
            "loss": losses_all[t],
            "vix_prev": vix[t - 1],
            "sigma_ewma": sigma_path[t],
        }
        for a in a_list:
            key = f"{int(round(a * 100))}"
            rec[f"var{key}_hs"] = R.hs_var(win, a)
            rec[f"var{key}_norm"] = R.normal_var(sigma_path[t], a)
            rec[f"var{key}_t"] = R.t_var(tp, a)
        rec["es975_hs"] = R.hs_es(win, a_es)
        rec["es975_norm"] = R.normal_es(sigma_path[t], a_es)
        rec["es975_t"] = R.t_es(tp, a_es)
        rows.append(rec)
    fc = pd.DataFrame(rows).set_index("date")
    fc.to_csv(REPORT_DIR / "tables" / "oos_forecasts.csv")
    say(f"[forecast] {len(fc)} out-of-sample days")

    # ---------- backtests ----------
    bt: list[dict[str, Any]] = []
    breach_store: dict[str, np.ndarray] = {}
    for a in a_list:
        key = f"{int(round(a * 100))}"
        for m, label in [("hs", "Historical simulation"), ("norm", "Normal, EWMA"), ("t", "Student-t, rolling MLE")]:
            br = (fc["loss"].to_numpy() > fc[f"var{key}_{m}"].to_numpy()).astype(int)
            breach_store[f"{key}_{m}"] = br
            kp = R.kupiec_pof(br, a)
            ch = R.christoffersen_independence(br)
            lo, hi = R.block_bootstrap_rate(br, int(cfg["block_bootstrap"]), int(cfg["n_bootstrap"]), int(cfg["seed"]))
            bt.append(
                {
                    "confidence": a,
                    "method": label,
                    "key": f"{key}_{m}",
                    "exceptions": kp["exceptions"],
                    "expected": kp["expected"],
                    "breach_rate": kp["observed_rate"],
                    "breach_rate_ci_low": lo,
                    "breach_rate_ci_high": hi,
                    "kupiec_lr": kp["lr"],
                    "kupiec_p": kp["p_value"],
                    "christoffersen_lr": ch["lr_ind"],
                    "christoffersen_p": ch["p_value"],
                    "p_breach_after_breach": ch["p11"],
                    "p_breach_after_calm": ch["p01"],
                }
            )
    bt_df = pd.DataFrame(bt)
    bt_df.to_csv(REPORT_DIR / "tables" / "backtest_var.csv", index=False)

    # Expected Shortfall backtest: Acerbi-Szekely Z2 at 97.5% (0 = adequate, negative = ES too low)
    es_test: dict[str, float] = {}
    L = fc["loss"].to_numpy()
    N = len(L)
    v975 = {
        "hs": np.array([R.hs_var(losses_all[t - W : t], a_es) for t in range(W, n)]),
        "norm": R.normal_var(1.0, a_es) * sigma_path[W:n],
        "t": np.array([R.t_var(R.t_params(losses_all[t - W : t]), a_es) for t in range(W, n)]),
    }
    for m in ["hs", "norm", "t"]:
        exceed = (L > v975[m]).astype(float)
        es = fc[f"es975_{m}"].to_numpy()
        es_test[m] = float(-(1.0 / (N * (1 - a_es))) * np.sum(exceed * L / es) + 1.0)
    say(f"[ES] Z2 (0 = adequate): {es_test}")

    # ---------- Basel traffic light (last 250 OOS days, 99%) ----------
    last = int(cfg["backtest_last_days"])
    tl: dict[str, dict[str, Any]] = {}
    for m in ["hs", "norm", "t"]:
        br = breach_store[f"99_{m}"][-last:]
        tl[m] = R.basel_traffic_light(int(br.sum()))
    say(f"[basel] traffic light (last {last}d): {tl}")

    # ---------- regime split: previous-day VIX above/below median (descriptive only) ----------
    med = float(np.median(fc["vix_prev"]))
    regime: dict[str, dict[str, float]] = {}
    for m in ["hs", "norm", "t"]:
        br = breach_store[f"99_{m}"]
        hi_mask = fc["vix_prev"].to_numpy() > med
        regime[m] = {
            "breach_rate_high_vix": float(br[hi_mask].mean()),
            "breach_rate_low_vix": float(br[~hi_mask].mean()),
            "days_high_vix": int(hi_mask.sum()),
        }
    regime_out: dict[str, Any] = {**regime, "vix_median_prev_day": med}

    # ---------- stress windows ----------
    stress_defs = {"covid_crash_2020": ("2020-02-19", "2020-04-30"), "rate_shock_2022": ("2022-01-01", "2022-12-31")}
    stress: dict[str, Any] = {}
    for name, (s, e) in stress_defs.items():
        sub = fc.loc[s:e]
        if len(sub) == 0:
            continue
        stress[name] = {
            "days": int(len(sub)),
            "worst_daily_loss": float(sub["loss"].max()),
            "worst_day": str(sub["loss"].idxmax().date()),
            "hs99_breaches": int((sub["loss"] > sub["var99_hs"]).sum()),
            "norm99_breaches": int((sub["loss"] > sub["var99_norm"]).sum()),
            "t99_breaches": int((sub["loss"] > sub["var99_t"]).sum()),
            "avg_hs99_var": float(sub["var99_hs"].mean()),
            "avg_norm99_var": float(sub["var99_norm"].mean()),
        }

    # ---------- limits and capital ----------
    limit = float(cfg["daily_var_limit_pct"]) / 100
    limit_days = {m: int((fc[f"var99_{m}"] > limit).sum()) for m in ["hs", "norm", "t"]}
    cap = R.market_risk_capital(fc["var99_hs"].to_numpy(), int(tl["hs"]["exceptions"]), float(cfg["portfolio_usd"]))

    # ---------- headline numbers ----------
    last_row = fc.iloc[-1]
    headline = {
        "as_of": str(fc.index[-1].date()),
        "var99_1d_usd_hs": float(last_row["var99_hs"] * cfg["portfolio_usd"]),
        "var99_1d_usd_norm": float(last_row["var99_norm"] * cfg["portfolio_usd"]),
        "var99_1d_usd_t": float(last_row["var99_t"] * cfg["portfolio_usd"]),
        "es975_1d_usd_hs": float(last_row["es975_hs"] * cfg["portfolio_usd"]),
        "var99_1d_pct_hs": float(last_row["var99_hs"] * 100),
    }

    # ---------- figure ----------
    _figure(fc)

    res = {
        "data": {
            "start": str(dates[0].date()),
            "end": str(dates[-1].date()),
            "days": int(n),
            "oos_days": int(len(fc)),
            "window": W,
            "portfolio": {
                "w_equity": cfg["w_equity"],
                "w_bond": cfg["w_bond"],
                "mod_duration_bond": cfg["mod_duration_bond"],
                "portfolio_usd": cfg["portfolio_usd"],
            },
        },
        "backtest": bt,
        "es_z2": es_test,
        "traffic_light_last250_99": tl,
        "regime": regime_out,
        "stress": stress,
        "limit": {"daily_var_limit_pct": cfg["daily_var_limit_pct"], "days_over_limit_99": limit_days},
        "capital": {
            "portfolio_usd": cfg["portfolio_usd"],
            "multiplier": cap.multiplier,
            "var_10d_usd_last": cap.var_10d_usd,
            "avg_var_10d_60d_usd": cap.avg_var_10d_60d_usd,
            "capital_usd": cap.capital_usd,
            "note": "10-day VaR via square-root-of-time",
        },
        "headline": headline,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (REPORT_DIR / "metrics.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    from marketrisk.report import write_market_markdown

    write_market_markdown(res, bt_df)
    say(f"[done] {res['runtime_seconds']} s")
    return res


def _figure(fc: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(fc.index, fc["loss"] * 100, color="0.6", lw=0.6, label="realised loss (% of portfolio)")
    ax.plot(fc.index, fc["var99_hs"] * 100, color="tab:red", lw=1.0, label="99% VaR, historical")
    ax.plot(fc.index, fc["var99_norm"] * 100, color="tab:blue", lw=1.0, label="99% VaR, EWMA normal")
    ax.plot(fc.index, fc["var99_t"] * 100, color="tab:green", lw=1.0, label="99% VaR, Student-t")
    br = fc["loss"] > fc["var99_hs"]
    ax.scatter(fc.index[br], fc["loss"][br] * 100, s=10, color="black", zorder=5, label="HS 99% breaches")
    ax.set_ylabel("Loss, % of portfolio (positive = loss)")
    ax.set_title("Out-of-sample VaR backtest: 60% S&P 500 / 40% 10y Treasury (FRED data)")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "figures" / "var_backtest.png", dpi=130)
    plt.close(fig)
