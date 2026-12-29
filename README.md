# Financial Risk Model: Credit and Market Risk

One repository, two risk disciplines, both on public real data:

* **Credit risk** (`creditrisk`): leakage-proof default model; WoE/PDO scorecard as the interpretable champion; calibrated LightGBM challenger; cost-based decision policy; fairness monitoring for an ECOA-protected attribute; reason codes; CLI and FastAPI service.
* **Market risk** (`marketrisk`): VaR and Expected Shortfall for a 60/40 equity–Treasury portfolio using FRED data; historical, EWMA-normal and Student-t estimators; out-of-sample backtests (Kupiec, Christoffersen, block bootstrap); Basel traffic light; Z2 ES test; stress windows; limits and a capital illustration.

> Scope: research and portfolio-grade implementation on public data. Credit: a 2011 competition
> dataset. Market: FRED series with an assumed portfolio. Neither is a production model. See
> [docs/limitations.md](docs/limitations.md) and [docs/market/limitations.md](docs/market/limitations.md).

## Market risk headline (latest day, 2026-12-24)

| Measure | Value |
|---|---|
| 1-day 99% VaR, historical | USD 1.81m (1.81% of USD 100m) |
| 1-day 99% VaR, EWMA normal / Student-t | USD 1.98m / USD 1.74m |
| 1-day 97.5% ES, historical | USD 1.88m |
| 99% breaches, last 250 days (HS / EWMA / t) | 3 (green) / 7 (yellow, plus 0.65) / 3 (green) |
| Out-of-sample 99% breach rate (HS / EWMA / t) | 1.36% / 2.36% / 1.51%, expected 1.00% |

Full results: [reports/market/market_results.md](reports/market/market_results.md). Methodology: [docs/market/methodology.md](docs/market/methodology.md). Figure: `reports/market/figures/var_backtest.png`.

## Headline results (held-out test, read once)

| Model | AUC [95% CI] | Average precision | Brier | ECE | Hosmer–Lemeshow p |
|---|---|---|---|---|---|
| **Champion: WoE scorecard** (interpretable, reason codes) | 0.8565 [0.8473, 0.8655] | 0.3817 | 0.0505 | 0.0081 | < 0.001 (see §Limitations) |
| **Challenger: LightGBM** (calibrated) | 0.8635 [0.8546, 0.8722] | 0.3947 | 0.0492 | 0.0022 | 0.273 |

* Challenger − champion AUC: **+0.0070** [0.0042, 0.0099] (paired bootstrap): the cost of
  interpretability is small but statistically detectable.
* Imbalance handling: SMOTE **reduced** AUC (0.8620 → 0.8560) and worsened Brier on validation,
  so SMOTE is **not** used. Evidence: `reports/tables/imbalance_ablation_validation.csv`.
* Decision policy: approve iff calibrated PD < **0.1667** (= gain / (gain + loss) with
  gain 1, loss 5). Test profit per applicant **0.714** vs **0.653** for a naive 0.5 threshold.
* Fairness: approval rate for applicants 62+ (ECOA-protected) is 0.970 vs 0.894 under 62
  (DIR 1.085). Observed default rates are 2.5% vs 8.3%. Age is **never a model input**.
  Excluding age costs 0.0032 AUC [0.0016, 0.0049].

Full tables: [reports/results.md](reports/results.md) (generated from `reports/metrics.json`).

## Quick start

```bash
git clone <this repo> && cd credit-risk-scoring
python -m venv .venv && source .venv/bin/activate
make setup          # installs pinned dependencies (pyproject.toml)
make data           # downloads public data, verifies SHA-256, converts to CSV
make train          # credit pipeline: ~2 minutes on 2 CPU cores
make market         # market risk: downloads FRED data, runs VaR/ES backtests (~4 minutes)
make test           # all tests
creditrisk score --income 9000 --utilization 0.05 --debt-ratio 0.2
make serve          # FastAPI at http://localhost:8000/docs
```

Docker (serving only, after `make train`):

```bash
docker build -t credit-scoring . && docker run -p 8000:8000 credit-scoring
```

## Method in one paragraph

Data rules that do not learn from data (dropping `age < 18`, flagging sentinel codes 96/98,
capping utilisation at 1 with a flag) run before the split. Everything that *learns*
(medians, 99.5th-percentile caps, bins, WoE, logistic coefficients, SMOTE, Platt calibration)
is fitted on the 60% train split only. Validation (20%) is used for early stopping, the
imbalance-method and hyper-parameter choices, the challenger choice and calibration. The test
split (20%) is read once. Points are exactly additive: `score = intercept + Σ points`, so every
decision has exact reason codes.

## Repository layout

```
configs/            base.yaml, policy.yaml (credit); market.yaml (market risk)
src/creditrisk/     credit: data, transformers, scorecard, models, calibration, metrics, policy,
                    fairness, stability, pipeline, report, serving, api, cli
src/marketrisk/     market: data (FRED), risk (VaR/ES/backtests/capital), pipeline, report
tests/              unit, leakage, artifact, reproduction (credit) and market tests
reports/market/     metrics.json, market_results.md, tables/, figures/
artifacts/          scorecard.json, challenger_lightgbm.txt, challenger_meta.json, manifest.json
reports/            metrics.json, results.md, tables/*.csv, figures/*.png
docs/               data dictionary, model card, technical report, validation report,
                    limitations, audit traceability, self-assessment, defence Q&A
```

## Reproducibility

* Seeds, split sizes, caps and grids live in `configs/`. Nothing is hard-coded in the pipeline.
* Dependencies are pinned in `pyproject.toml`; the full environment of the reported run is in
  `requirements-lock.txt`.
* The raw data is verified by SHA-256 (`data/raw/MANIFEST.json`). Row counts and class balance
  are asserted in `tests/test_reproduction.py`.
* Models are saved as **JSON / native text only** (no pickle). A round-trip test proves the
  saved challenger reproduces the in-memory model exactly (max |Δ PD| = 0).
* CI runs lint, type check and unit tests on synthetic data (the licensed file is not needed).

## Data

Market risk: FRED series (S&P 500, 10-year Treasury yield, VIX), downloaded by `creditrisk market-download`, with SHA-256 manifest.

Credit risk: Give Me Some Credit (Kaggle, 2011 competition), 150,000 rows, 10 features, target
`SeriousDlqin2yrs` (6.684% positive). The file is **not** redistributed here. See
[docs/data_dictionary.md](docs/data_dictionary.md) and the `LICENSE` data notice.

## Documentation

* [Technical report](docs/technical_report.md): problem framing, methodology, experiment design, statistics, results.
* [Validation report](docs/validation_report.md): independent-review style findings and conclusions.
* [Model card](docs/model_card.md): intended use, limits, monitoring plan.
* [Market risk methodology](docs/market/methodology.md) · [Market limitations](docs/market/limitations.md).
* [Limitations](docs/limitations.md) · [Audit traceability](docs/audit_traceability.md) · [Self-assessment](docs/self_assessment.md) · [Defence Q&A](docs/defense_qa.md)

## License

Code: MIT. Data: not included; original competition terms apply.
