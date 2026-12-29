# Independent-style validation report (v1.0.0)

Scope: conceptual soundness, implementation verification, outcome analysis and limitations, for the scorecard champion and LightGBM challenger. Numbers are from `reports/metrics.json`. This is written in the form of an internal validation, but it has **not** been reviewed by an independent validator.

## 1. Conceptual soundness
| Area | Assessment | Evidence |
|---|---|---|
| Target definition | Matches the public description (90+ dpd in 2 years). Not a loss definition | `docs/data_dictionary.md` |
| Feature choice | Protected attribute excluded; collinear totals and a mis-named ratio removed | `data.py` (`PROTECTED`, `MODEL_FEATURES`) |
| Choice of champion | Interpretable WoE scorecard, needed for reason codes | `scorecard.py` |
| Challenger | Gradient boosting, calibrated, used as a benchmark for the cost of interpretability | AUC +0.0070 [0.0042, 0.0099] |
| Imbalance handling | SMOTE not justified; tested against class weights and no correction on validation | `reports/tables/imbalance_ablation_validation.csv` |
| Decision policy | Expected-profit break-even (1/6) rather than 0.5 | `policy.py`, `policy.yaml` |

## 2. Implementation verification
* **Leakage:** every learned statistic is fitted on train. Tests check that caps and medians ignore test values (`tests/test_leakage.py`).
* **Selected model = saved model:** round-trip max |Δ PD| = 0.00 on 500 test rows (`artifact_round_trip_max_abs_diff`).
* **Additivity of points:** tested (`tests/test_scorecard.py::test_points_are_additive`).
* **PDO arithmetic:** doubling the odds moves the score by exactly the PDO (tested).
* **Reproducibility checks:** raw counts, class balance and sentinel count match the public specification (`tests/test_reproduction.py`).
* **Static quality:** ruff, mypy, 37 passing tests, 52% line coverage.

## 3. Outcome analysis (test)
| Result | Value | Reading |
|---|---|---|
| AUC champion / challenger | 0.8565 / 0.8635 | Good discrimination for this dataset |
| KS champion / challenger | 0.556 / 0.572 | Both in the 'good' band (0.4–0.6) for consumer scoring |
| Calibration in the large | 0.0669 vs 0.0668 | Pass |
| Decile calibration (champion) | max gap about 1.3 pp, deciles 4 and 9 | **Finding F-1: HL fails** |
| Decile calibration (challenger) | max gap about 0.6 pp | Pass (HL p = 0.273) |
| Score PSI train→test | 0.0004 | Stable (sampling only, not temporal) |
| Profit at break-even vs 0.5 | 0.714 vs 0.653 | Policy adds value under stated costs |

## 4. Findings
* **F-1 (Major): champion scorecard fails Hosmer–Lemeshow** (p < 0.001) after Platt recalibration, because the logit-linear map cannot correct mid-decile deviations. Effect: PD for those deciles is off by about 1 pp. Remedy: monotone binning with isotonic or score-band recalibration, then re-validate.
* **F-2 (Major): no out-of-time test is possible.** Dataset has no time column. Remedy: use the Freddie Mac Single-Family Loan-Level Dataset (see Section 6).
* **F-3 (Major): fairness analysis covers age only.** Remedy: obtain protected-class data under a permitted process, or use proxy-testing methods with counsel.
* **F-4 (Moderate): costs are assumed.** Remedy: obtain measured margins and LGD/EAD.
* **F-5 (Minor): reason-code counterfactual test is weak** (79% flip rate on the top reason is high but does not prove minimality).
* **F-6 (Minor): unit coverage 52%.** Remedy: add unit tests for pipeline stages.

## 5. Overall opinion
The pipeline is **fit for research and for demonstrating method**. It is **not fit for production** until F-1 to F-3 are closed. The challenger is the better probability estimator. The scorecard is the better governance candidate, but only after F-1 is fixed.

## 6. Recommended next validation step
Replace the dataset with the Freddie Mac Single-Family Loan-Level Dataset: real US mortgage performance, monthly history, and a time dimension. Terms: free registration, free for non-commercial academic/research use, and a licence is required for commercial redistribution (per the Freddie Mac dataset page). It would also allow LGD estimation and OOT validation.
