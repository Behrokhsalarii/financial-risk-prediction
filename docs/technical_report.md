# Technical report: calibrated consumer credit default scoring

## 1. Problem and business decision
A lender must decide whether to approve a consumer applicant. The decision depends on the probability of default (PD) and on the economics of a good vs bad approval. The model therefore has to (a) rank applicants, (b) output calibrated probabilities that can enter a profit calculation, (c) give a reason for each decline, and (d) show that its outcomes do not depend on a protected characteristic beyond what risk explains.

Our decision rule approves an applicant when `(1 − PD)·gain − PD·loss > 0`, i.e. PD < gain / (gain + loss). With gain 1 and loss 5 (illustrative), the cut-off is 1/6.

## 2. Data
Give Me Some Credit, 150,000 applicants, 10 raw features, 2-year delinquency target (6.684% positive). Cleaning rules are defined in `data.py` and logged (`reports/metrics.json → data`). One row with age 0 is dropped. The 269 rows with sentinel codes 96/98 are set to missing and flagged (default rate 54.6%). Utilisation above 1 (3,321 rows) is flagged and capped at 1.

## 3. Experimental design
* **Split:** stratified 60/20/20 (train 89,999; validation 30,000; test 30,000), seed 42.
* **Train:** all fitting, including caps (99.5th percentile), medians, WoE bins and coefficients, SMOTE (when used).
* **Validation:** early stopping, imbalance method (none, class weight, SMOTE), hyper-parameter grid, challenger selection, Platt calibration.
* **Test:** read once, after all choices are frozen.
* **Inference:** bootstrap with 1,000 resamples for AUC and AP; paired bootstrap for model differences.

Hyper-parameter grids: XGBoost depth {3, 5}; LightGBM leaves {15, 31}; random forest min leaf {50, 200}; learning rate 0.05, early stopping patience 50.

## 4. Champion: WoE scorecard
Each feature is binned on train: exact categories for low-cardinality counts (rare values merged into the next retained category), quantile bins for continuous features, and a separate missing bin. Weight of evidence is `woe = ln(%good / %bad)` with smoothing 0.5. Empty bins get WoE 0. A logistic regression is fitted on the WoE matrix. Scaling: factor = PDO / ln 2 = 28.85; offset = base score − factor · ln(base odds), base score 600 at the portfolio base odds of 14.0:1.

Points for a bin are `−factor · β · woe`, so the score is exactly `intercept + Σ points`. Reason codes are the features whose points fall furthest below their best bin. This is exact for the scorecard and avoids the approximations of post-hoc attribution.

Three design decisions changed the result, and each was checked against the data:
1. Quantile edges created an empty first bin for count features with many zeros. This was fixed by using exact categories for integers up to 25 distinct values. The test AUC rose from 0.828 to 0.856.
2. Redundant missingness flags were dropped from the scorecard only, to avoid double counting.
3. Platt recalibration on validation was folded into β and b₀ (β′ = aβ, b₀′ = ab₀ + c). This keeps the points table complete. It improved ECE only slightly (0.0088 → 0.0081). The Hosmer–Lemeshow failure remains (see §7).

## 5. Challenger: gradient boosting
All models share one preprocessing contract: cap at the train 99.5th percentile, then impute the train median. Missingness flags are kept as inputs. Imbalance ablation on validation (XGBoost, depth 3, identical features):

| Method | AUC | AP | Brier (Platt) | Log loss (Platt) |
|---|---|---|---|---|
| none | 0.8620 | 0.3995 | 0.0490 | 0.1783 |
| class weight | 0.8609 | 0.4005 | 0.0490 | 0.1786 |
| SMOTE | 0.8560 | 0.3554 | 0.0508 | 0.1835 |

Selection rule: lowest validation log loss after calibration → **no correction**. SMOTE lowers AUC and AP and worsens calibration, consistent with the known effect of synthetic oversampling on probability estimates. Class weight changes the raw mean PD (0.31 vs base rate 0.067) and is fixed only by recalibration, with no gain in ranking.

The grid selected LightGBM with 15 leaves (validation log loss 0.17779). Random forest and logistic regression are benchmarks only.

## 6. Results (test)
| Model | AUC [95% CI] | AP [95% CI] | KS | Brier | ECE | HL p |
|---|---|---|---|---|---|---|
| Scorecard (champion) | 0.8565 [0.8473, 0.8655] | 0.3817 [0.3583, 0.4045] | 0.556 | 0.0505 | 0.0081 | < 0.001 |
| LightGBM (challenger) | 0.8635 [0.8546, 0.8722] | 0.3947 [0.3699, 0.4179] | 0.572 | 0.0492 | 0.0022 | 0.273 |
| Scorecard with age (benchmark) | 0.8597 | 0.3854 | 0.564 | 0.0503 | 0.0077 | < 0.001 |
| Logistic regression | 0.8529 [0.8439, 0.8619] | 0.3757 [0.3520, 0.3986] | 0.552 | 0.0509 | 0.0089 | < 0.001 |
| Random forest | 0.8633 [0.8546, 0.8718] | 0.3907 [0.3660, 0.4134] | 0.578 | 0.0494 | 0.0020 | 0.246 |

Paired challenger − champion: AUC +0.0070 [0.0042, 0.0099]; AP +0.0130 [0.0025, 0.0244]. The difference is small but statistically detectable.

### Decision policy
| Policy (test) | Cut-off PD | Approval rate | Default rate among approved | Profit / applicant |
|---|---|---|---|---|
| Naive 0.5 | 0.50 | 97.7% | 5.5% | 0.653 |
| Break-even (costs) | 0.167 | 91.5% | 3.7% | 0.714 |
| Validation optimum | 0.150 | 90.7% | 3.5% | 0.716 |

Cost-ratio sensitivity: at 1:3 the break-even is 0.25 (profit 0.780); at 1:10 it is 0.091 (profit 0.585). The naive 0.5 threshold is worst at 1:10 (0.383).

### Fairness
Approval rates: 97.0% for applicants 62+ vs 89.4% under 62 (DIR 1.085). Observed default rates: 2.5% vs 8.3%. Within PD deciles, the mean approval gap is 0.005 (max 0.048). With a PD-threshold rule, the approval gap is explained by risk, which matches the observed default gap. The age-excluded model costs 0.0032 AUC [0.0016, 0.0049]. Age is never an input to the deployed models.

### Stability
Score PSI train vs test: 0.0004 (stable). Maximum feature PSI: 0.0006. Random partitions cannot detect temporal drift.

### Reason codes
For 2,000 sampled rejections, replacing the top reason with its best-scoring bin flips the decision to approve for 78.9% of applicants. This is an upper-bound style check, not a proof of minimality.

## 7. Known weaknesses
* **Scorecard calibration.** Deciles 4 and 9 are off by about 1 pp. The champion fails HL (p < 0.001). The mean PD is correct, so the error is mid-range and non-linear. Remedy: isotonic recalibration per score band, then HL re-test.
* **No out-of-time validation.** Dataset has no time column.
* **Public, dated data.** Not representative of a current portfolio.
* **Cost parameters are assumptions.**

## 8. Reproducibility
`make all` reproduces data download (with SHA-256 check), training, tests and reports in about 2 minutes on 2 CPU cores. Exact package versions are in `requirements-lock.txt`. Artifacts are native formats only (JSON and LightGBM text). A round-trip test confirms the saved challenger returns identical PDs.

## 9. References
* Basel Committee on Banking Supervision (2005). *Studies on the Validation of Internal Rating Systems*. Working Paper 14.
* Board of Governors of the Federal Reserve / OCC (2011). *SR 11-7: Supervisory Guidance on Model Risk Management*.
* Siddiqi, N. (2017). *Intelligent Credit Scoring: Building and Implementing Better Credit Risk Scorecards*, 2nd ed. Wiley.
* Thomas, L.C., Edelman, D.B., Crook, J.N. (2002). *Credit Scoring and Its Applications*. SIAM.
* Hosmer, D.W., Lemeshow, S. (1980). A goodness-of-fit test for the logistic regression model. *Communications in Statistics*.
* DeLong, E.R., DeLong, D.M., Clarke-Pearson, D.L. (1988). Comparing the areas under two or more correlated ROC curves. *Biometrics*.
* Chawla, N.V. et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *JAIR*.
* van den Goorbergh, R. et al. (2022). The harm of class imbalance corrections for risk prediction models. *JAMIA*.
* Hand, D.J., Yu, K. (2001). Idiot's Bayes — not so stupid after all? *International Statistical Review*.
* Van Calster, B. et al. (2019). Calibration: the Achilles heel of predictive analytics. *BMC Medicine*.
* Barocas, S., Selbst, A.D. (2016). Big data's disparate impact. *California Law Review*.
* Platt, J. (1999). Probabilistic outputs for support vector machines. In *Advances in Large Margin Classifiers*.
* Regulation B (ECOA), 12 CFR Part 1002 — prohibition on age discrimination and rules on age as a factor.
