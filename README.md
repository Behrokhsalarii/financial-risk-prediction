# Calibrated Consumer Credit Default Scoring

An end-to-end credit risk project: data-quality rules, leakage-proof training, a
**WoE logistic scorecard with PDO scaling as the interpretable champion**, a
**calibrated gradient-boosting challenger**, a **cost-based decision policy**, fairness
monitoring for an ECOA-protected attribute, reason codes, a CLI, a FastAPI service,
tests, CI, and validation documentation.

> Scope: this is a research and portfolio-grade implementation on a public 2011 dataset
> ("Give Me Some Credit"). It is **not** a production credit model. See
> [docs/limitations.md](docs/limitations.md) before drawing any business conclusion.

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
make train          # full pipeline: ~2 minutes on 2 CPU cores
make test           # 37 tests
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
configs/            base.yaml (seed, split, caps, grids), policy.yaml (cost assumptions)
src/creditrisk/     data, transformers, scorecard, models, calibration, metrics, policy,
                    fairness, stability, pipeline, report, serving, api, cli
tests/              unit, leakage, artifact, reproduction tests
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

Give Me Some Credit (Kaggle, 2011 competition), 150,000 rows, 10 features, target
`SeriousDlqin2yrs` (6.684% positive). The file is **not** redistributed here. See
[docs/data_dictionary.md](docs/data_dictionary.md) and the `LICENSE` data notice.

## Documentation

* [Technical report](docs/technical_report.md): problem framing, methodology, experiment design, statistics, results.
* [Validation report](docs/validation_report.md): independent-review style findings and conclusions.
* [Model card](docs/model_card.md): intended use, limits, monitoring plan.
* [Limitations](docs/limitations.md) · [Audit traceability](docs/audit_traceability.md) · [Self-assessment](docs/self_assessment.md) · [Defence Q&A](docs/defense_qa.md)

## License

Code: MIT. Data: not included; original competition terms apply.
