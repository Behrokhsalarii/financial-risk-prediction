# Audit traceability: every finding in the external audit report

Status key: **Fixed** = change made and evidenced; **Partial** = improved, residual gap stated; **Documented** = limitation stated, not removed; **Replaced** = addressed by a different mechanism.

| ID | Sev. | Finding (short) | Status | Evidence in this repo |
|---|---|---|---|---|
| F-01 | Blocker | SMOTE lowers accuracy of probabilities and ranking | Fixed | SMOTE not used; ablation in `reports/tables/imbalance_ablation_validation.csv` |
| F-02 | Blocker | Uncalibrated PD on scorecard (11.8× error at cut-off) | Partial | Platt folded into scorecard; mean PD 0.0669 vs 0.0668; HL still fails in deciles 4 and 9 (see limitations §5) |
| F-03 | Critical | Saved model ≠ selected model | Fixed | Saved JSON/text model; round-trip max Δ = 0 (`test_xgboost_artifact_round_trip`, `artifact_round_trip_max_abs_diff`) |
| F-04 | Critical | Model selected on test | Fixed | All choices on validation; test read once (`pipeline.py` protocol) |
| F-05 | Critical | Fixed 0.5 threshold without costs | Fixed | Break-even 1/6 from explicit costs; sensitivity 1:3, 1:5, 1:10 |
| F-06 | Critical | Accuracy reported as quality | Fixed | Accuracy never reported; AUC, AP, KS, Brier, LogLoss, ECE reported |
| F-07 | Critical | No calibration metrics | Fixed | Brier, log loss, ECE, Hosmer–Lemeshow, decile curves (`metrics.py`, `calibration.py`) |
| F-08 | Critical | Age used as a feature, no fairness analysis | Fixed | Age excluded from inputs; DIR, matched-risk gap, age-ablation cost (`fairness.py`) |
| F-09 | Major | No OOT validation or PSI | Partial | PSI train vs test added; OOT impossible without time column (disclosed) |
| F-10 | Major | Cross-validation imported but unused | Fixed | Unused code removed; ruff clean |
| F-11 | Major | Statistics computed on full data before split | Fixed | Transformers fitted in train only; `test_leakage.py` |
| F-12 | Major | Sentinel codes 96/98 treated as counts | Fixed | Set to missing and flagged (`clean()`, rule R2) |
| F-13 | Major | Median imputation hides missingness | Partial | Explicit missing bins and flags; three-policy comparison not run |
| F-14 | Major | `DebtToIncome` is not a ratio | Fixed | Removed; `DebtRatio` capped on train quantile |
| F-15 | Major | No WoE/IV or decile lift table | Partial | WoE scorecard and decile calibration/gain table; IV table and lift column not produced |
| F-16 | Minor | Collinear total column | Fixed | `TotalPastDue` excluded; redundant flags removed from scorecard |
| F-17 | Minor | Arbitrary cap of 2 | Fixed | Domain rule at 1 with explicit flag (`clean()`, rule R3) |
| F-18 | Minor | Label–feature overlap (90+ dpd counts) | Documented | Stated in data dictionary and limitations |
| F-19 | Minor | Silent row drop | Fixed | Drop counts logged in `reports/metrics.json → data` |
| F-20 | Minor | No confidence intervals or tests for model differences | Fixed | Bootstrap CIs and paired bootstrap (DeLong not used) |
| F-21 | Minor | KS ties, no CI | Partial | Ties handled through ROC thresholds; no KS CI |
| F-22 | Minor | SMOTE without justification | Fixed | Ablation against class weight and none |
| F-23 | Minor | Age removal cost not measured | Fixed | Cost 0.0032 AUC [0.0016, 0.0049] |
| F-24 | Major | No reason codes | Fixed | Exact scorecard reason codes; faithfulness counterfactual (weak test, disclosed) |
| F-25 | Major | No tests, CI, lint or types | Fixed | 37 tests, GitHub Actions CI, ruff, mypy |
| F-26 | Major | Unpinned dependencies | Fixed | Pinned in `pyproject.toml`; `requirements-lock.txt` |
| F-27 | Major | No CLI, API or Docker | Fixed | `creditrisk` CLI, FastAPI app, Dockerfile (Streamlit not built) |
| F-28 | Major | No model card or versioning | Fixed | `docs/model_card.md`; `artifacts/manifest.json` with SHA-256 |
| F-29 | Minor | Magic numbers and dead code | Fixed | All parameters in `configs/*.yaml` |
| F-30 | Minor | Notebook not executed | Replaced | No notebook; the executed pipeline writes its outputs to `reports/` |
| F-31 | Minor | Single upload commit | Partial | Repository initialised with a descriptive commit; the original history cannot be rebuilt |
| F-32 | Minor | No data download, checksum or dictionary | Fixed | `data.download()` with SHA-256; `docs/data_dictionary.md` |
| F-33 | Major | Pickle for model storage | Fixed | No pickle anywhere; test enforces this (`test_no_pickle_in_package`) |
| F-34 | Major | "Deployable, interpretable" claim not supported | Fixed | README claims revised to match evidence; limitations listed |
| F-35 | Major | PDO parameters invented, not derived | Fixed | Base odds derived from the portfolio base rate (14.0:1); PDO 20 and base score 600 are standard conventions, stated as such |
| F-36 | Major | No data licence, citation or decision log | Fixed | `LICENSE` data notice; dataset cited; decisions recorded in this table |
| F-37 | Major | No scientific references | Fixed | `docs/technical_report.md` §9 |
| F-38 | Major | No limitations, ethics or privacy section | Fixed | `docs/limitations.md`; fairness and ethics in model card |
| F-39 | Major | No model risk framework or independent validation document | Partial | `docs/validation_report.md` in validation style; not independently reviewed |
| F-40 | Info | Missing data licence | Fixed | Data notice in `LICENSE` |

Summary over the 40 findings: Fixed 31, Partial 7, Documented 1, Replaced 1. The table above is the source of truth.
