# Market risk methodology

## Scope
A two-factor linear-exposure portfolio: **60% long S&P 500** and **40% long 10-year US Treasury**, USD 100 million notional (illustrative). Horizon: 1 trading day. Confidence: 95% and 99% VaR, 97.5% Expected Shortfall (Basel FRTB level).

## Data
| Series (FRED) | Use | Coverage used |
|---|---|---|
| SP500 | equity return factor | 2017-01-03 to 2026-12-24 after alignment |
| DGS10 | 10y yield change factor (rates) | same window |
| VIXCLS | regime descriptor only (previous day) | same window |

Files are downloaded by `creditrisk market-download` and checked by SHA-256 (`data/raw/MARKET_MANIFEST.json`). The S&P 500 series on FRED covers about ten years of daily data, so the backtest window is about ten years, including the 2020 COVID crash and the 2022 rate shock.

## Loss and P&L
- Equity return: simple daily return of the index.
- Bond P&L: −D × Δy, with modified duration D = 7.0 (assumption for a 10-year par bond). Convexity is ignored.
- Portfolio loss L_t = −(0.6 · r_equity − 0.4 · D · Δy). Losses are positive numbers.

## Estimators (all use only information up to t−1)
1. **Historical simulation (HS):** empirical quantile of the previous 500 losses.
2. **Parametric normal with EWMA variance (RiskMetrics):** σ²_t = 0.94·σ²_{t−1} + 0.06·L²_{t−1}; VaR = z_α·σ_t.
3. **Student-t, rolling MLE:** fit location, scale and degrees of freedom to the previous 500 losses; VaR is the t-quantile. Degrees of freedom are floored at 2.1 so the variance is finite.

Expected Shortfall: HS takes the mean of losses beyond VaR; normal and t use closed forms.

## Backtesting protocol
- Out-of-sample: 1,991 forecast days. Nothing is tuned on this period; all parameters are in `configs/market.yaml`.
- **Kupiec POF:** is the breach rate equal to 1 − α?
- **Christoffersen independence:** do breaches cluster?
- **Block bootstrap (block 20, 1,000 resamples):** confidence interval for the breach rate, which respects clustering.
- **Basel traffic light:** exceptions in the last 250 days at 99% (green ≤ 4, yellow 5–9, red ≥ 10), with the standard plus factors 0.40 to 0.85.
- **Acerbi–Székely Z2 at 97.5%:** tests Expected Shortfall adequacy. Zero is adequate; negative means realised tail losses exceed forecast ES.

## Capital illustration
Internal-model style: capital = max(previous 10-day VaR, (3 + plus) × average 10-day VaR over 60 days). 10-day VaR uses square-root-of-time. This is an illustration of the rule, not a regulatory calculation.

## Limits
Internal limit: daily 99% VaR below 2% of portfolio value. Days over the limit are reported.
