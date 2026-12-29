# Defence Q&A (answers use the reported numbers)

**1. Why not SMOTE?**
On validation, SMOTE reduced AUC from 0.8620 to 0.8560 and average precision from 0.3995 to 0.3554. After Platt recalibration, its log loss was also worse (0.1835 vs 0.1783). The synthetic points change the probability scale and the ranking. We tested class weights too: no gain in ranking. The rule was to pick the method by validation log loss, and "none" won.

**2. Why is AUC not enough?**
AUC measures ranking only. Pricing, provisioning and the cut-off all depend on probability levels. We report Brier, log loss, ECE and HL, and we note that the scorecard still fails HL in the middle deciles.

**3. What is the decision threshold and why?**
Approve iff PD < 1/6. This is the break-even under gain 1 and loss 5 (both illustrative). It beats the 0.5 threshold by 0.061 profit per applicant on test (0.714 vs 0.653). The validation optimum (0.150) differs by 0.002 profit, so the rule is insensitive.

**4. Why use a scorecard if LightGBM is better?**
The challenger is better by AUC 0.0070 [0.0042, 0.0099]. The scorecard gives exact reason codes, which adverse action notices require, and its points can be audited line by line. We keep the challenger for monitoring and to measure the cost of interpretability.

**5. Did you use age?**
No. Age is excluded from every deployed model. It is used only to monitor approval and default by band. The benchmark that includes age is 0.0032 AUC better, and we report that cost.

**6. Is the approval gap for applicants 62+ a fair-lending problem?**
Approval for 62+ is 97.0% against 89.4% under 62 (DIR 1.085). Observed default is 2.5% vs 8.3%. Within PD deciles the gap averages 0.005. A PD-threshold rule therefore reflects risk, not age. This is a screening result, and counsel must still review it.

**7. How do you know the saved model is the one you tested?**
The artifact is saved in JSON and LightGBM text formats. We reload it, score 500 test rows, and get a maximum PD difference of 0. A unit test checks the round trip, and another checks that pickle is never used.

**8. Are there leaks?**
Caps, medians, bins, WoE, coefficients, SMOTE and Platt are all fitted on train or validation only. Tests check that caps ignore extreme test values and that medians come from train.

**9. Why did the first scorecard AUC differ from the final one?**
The first version created empty bins for count features with many zeros, which lost the 90-day-late signal. Test AUC was 0.828 before the fix and 0.856 after. The change is recorded in the technical report.

**10. What does the 0.999 / 0.789 reason-code number mean?**
On 2,000 sampled rejections, replacing the top reason with its best-scoring bin flips 78.9% of decisions to approve. This is a weak check. It shows the reason is decisive, but not that it is minimal.

**11. Is the scorecard well calibrated?**
The mean is correct (0.0669 vs 0.0668), but HL fails (p < 0.001) because deciles 4 and 9 are off by about 1 pp. The challenger passes (p = 0.273). We report this as a finding and do not hide it.

**12. Can you validate out of time?**
No. The file has no time column. The PSI (0.0004) compares random partitions, so it cannot detect drift. The recommended next step is the Freddie Mac loan-level dataset.

**13. Is this a production model?**
No. It is a public 2011 dataset, with assumed costs, no LGD/EAD, and no legal review. See `docs/limitations.md`.

**14. Why 37 tests and 52% coverage?**
The tests cover data rules, leakage, scorecard arithmetic, metrics, policy, fairness, artifacts, reproduction counts and the API. The pipeline and CLI are exercised by the full run, not by unit tests, which is why coverage is lower. We have not hidden this; CI enforces 50%.

**15. What is the single biggest risk in this work?**
Using a public dataset and assumed costs to make a business claim. Every table in the repository is labelled with its assumptions.
