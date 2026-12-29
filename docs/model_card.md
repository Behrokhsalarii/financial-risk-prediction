# Model card: credit default scoring (v1.0.0)

## Model details
* **Champion:** WoE logistic scorecard, 11 features (see `artifacts/scorecard.json`), PDO scaling (base score 600 at the portfolio base odds of 14.0:1, PDO 20), Platt recalibration folded into the coefficients on validation.
* **Challenger:** LightGBM (15 leaves, early stopping on validation), Platt-calibrated, 14 features incl. missingness flags. Saved as native text (`artifacts/challenger_lightgbm.txt`) with preprocessing caps and medians in `challenger_meta.json`.
* **Benchmarks (not deployed):** logistic regression, random forest, XGBoost, scorecard with age.
* **Owner:** the repository maintainer. **Version:** 1.0.0. **Training data cut:** public 2011 file, 149,999 rows.

## Intended use
* Ranking and estimating the 2-year delinquency probability of consumer applicants **in a research, teaching or model-development sandbox**.
* The decision rule (approve iff PD < 0.1667) and reason codes are demonstration outputs.

## Out-of-scope use
* Any real lending decision, credit limit or pricing. Any population other than consumer applicants resembling the 2011 file. Use in a jurisdiction without counsel review of age and other protected-class rules.

## Factors
* Protected attribute: **age (62+)** is excluded from model inputs and used only for monitoring.
* Missing income (19.8%) and dependents (2.6%) are handled explicitly.

## Metrics (test split, single read)
| Metric | Champion | Challenger |
|---|---|---|
| AUC | 0.8565 [0.8473, 0.8655] | 0.8635 [0.8546, 0.8722] |
| Average precision | 0.3817 | 0.3947 |
| Brier | 0.0505 | 0.0492 |
| ECE | 0.0081 | 0.0022 |
| HL p-value | < 0.001 | 0.273 |
| Mean PD vs observed rate | 0.0669 vs 0.0668 | 0.0670 vs 0.0668 |

## Training and evaluation data
Give Me Some Credit, stratified 60/20/20 split with seed 42 (train 89,999; validation 30,000; test 30,000).

## Ethical considerations and limitations
See [limitations.md](limitations.md). Key points: age-related disparity in approvals (DIR 1.085) mirrors a real risk difference in this data (default 2.5% vs 8.3%); the age-excluded model costs 0.0032 AUC. Legal review is not done.

## Monitoring plan (required before any production use)
| Signal | Frequency | Threshold / action |
|---|---|---|
| Score PSI (population) | monthly | < 0.10 stable; 0.10–0.25 investigate; > 0.25 retrain |
| Calibration by decile (observed vs predicted) | monthly, after 90-day performance window | any decile gap > 0.01 or HL p < 0.01: recalibrate |
| Approval rate by age band and DIR | monthly | DIR < 0.80 triggers fair-lending review |
| Reason-code stability | monthly | top-3 reason mix shift > 10 pp: review |
| Out-of-time AUC | quarterly | drop > 0.02 vs validation: retrain |

## Retraining policy
Retrain when a monitoring trigger fires, and at least annually. Each release must regenerate `reports/` and `artifacts/manifest.json`.
