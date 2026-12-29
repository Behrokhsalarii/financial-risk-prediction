# Market risk limitations

1. **Linear approximation.** Bond P&L uses duration only. Convexity and the term structure are ignored. Equity options, credit spreads and FX are not modelled.
2. **Assumed position and duration.** 60/40 weights and duration 7.0 are assumptions, not a real book. Results scale with notional but not with the mix.
3. **Short history for the equity factor.** FRED provides about ten years of daily S&P 500 data in this download. Longer backtests would need another source, such as a licensed vendor or a long monthly series.
4. **Square-root-of-time scaling** for 10-day capital is a simplification. Real horizons need overlapping or simulated multi-day losses.
5. **Backtest, not forward test.** Results are out-of-sample but come from one history. Parameter choices (500-day window, λ = 0.94, 2.1 df floor) were fixed in advance and not optimised, but they were not varied for sensitivity either.
6. **Clustering and regimes.** Historical VaR breached most during high-VIX days (2.2% vs 0.5% breach rate). The model reacts slowly after shocks, as the 2020 stress window shows (9 breaches in 51 days).
7. **Regulatory fit.** The traffic light and multiplier follow Basel conventions for illustration only. Actual use requires supervisory approval, a full backtest programme and stress testing.
8. **No liquidity horizon, no concentration adjustment, no model risk overlay.**
