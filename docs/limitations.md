# Limitations (read before using any number in this repository)

## Data
1. **Public 2011 competition dataset, not a bank portfolio.** Default rates, income distributions and the era are not representative of any current lender. Results must not be quoted as portfolio performance.
2. **No time dimension.** Out-of-time (OOT) validation and time-based PSI are impossible. The PSI reported is train vs test, a random partition, and only detects sampling drift.
3. **Target definition is fixed by the source** (90+ days past due within two years). It is not a loss definition. Expected loss uses no LGD or EAD, so the policy is a PD-only approximation.
4. **Sentinel codes 96/98** are treated as missing with a flag. Their meaning is inferred, not confirmed.

## Models and calibration
5. **The champion scorecard is not well calibrated in the middle deciles.** Test Hosmer–Lemeshow p < 0.001 and ECE 0.0081 after Platt recalibration. The mean PD is correct (0.0669 vs 0.0668), but deciles 4 and 9 deviate by about 1 percentage point. The challenger passes HL (p = 0.273) and has ECE 0.0022. Fixing the scorecard needs monotone binning with isotonic or score-band recalibration, which is future work.
6. **Platt calibration and hyper-parameter selection both use the validation split.** Validation metrics are therefore slightly optimistic. The test split is untouched by all choices, so test numbers are unbiased for the frozen pipeline.
7. **The imbalance ablation uses one depth (3) and one seed.** The effect sizes (AUC −0.006 for SMOTE) are much larger than the bootstrap uncertainty, but seed variance was not estimated.
8. **Single train/validation/test split.** No repeated cross-validation. Confidence intervals are bootstrap intervals over the test set only.

## Decision and business
9. **Costs are assumptions.** Gain 1 and loss 5 are illustrative normalised units. The break-even PD of 1/6 follows directly from them; sensitivity is shown for 1:3 and 1:10. A real policy needs measured margins, recovery rates and funding costs.
10. **The profit curve is flat near the optimum.** The analytic break-even (0.1667) gives profit 0.7141 versus 0.7158 at the validation optimum (0.150). The difference is 0.002 per applicant, so the exact cut-off is not sensitive.
11. **Approval rate is high (91.5%).** This reflects the low base rate. It says nothing about capacity or pricing.

## Fairness and compliance
12. **Age is excluded from model inputs, but this is not legal clearance.** Regulation B has specific rules on age. Empirically derived models may use age in limited ways, and counsel must review the use case.
13. **Only one protected attribute is analysed.** Race, sex, national origin and other protected classes are not in this dataset. A zero DIR problem for age does not imply fairness overall.
14. **Disparate impact ratio (DIR) is a screening heuristic.** The four-fifths rule is not a statistical test.
15. **Reason codes are faithful to the scorecard, but the counterfactual test is weak.** The test replaces the top reason with its best bin and counts flips (79% of sampled rejections). It does not prove that each reason is a sufficient or minimal explanation.

## Engineering
16. **Unit-test coverage is 52%.** The pipeline and CLI are covered by a full run, not by unit tests. CI enforces 50%.
17. **No Streamlit demo, no external validation, no load testing of the API.**
18. **Dependencies are pinned for one platform** (Linux, Python 3.13 in the reported run; CI uses 3.12).
