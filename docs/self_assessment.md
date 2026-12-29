# Self-assessment against the audit rubric (100 points)

This is an honest self-score. It is not a substitute for independent grading, and it does not claim 100/100. Each deduction is tied to a stated gap.

| Area (rubric weight) | Score | Evidence | Deductions and why |
|---|---|---|---|
| Statistical correctness and method (25) | 21 | Leakage-proof pipeline, validation-only choices, test read once, bootstrap CIs, paired tests, imbalance ablation | −2: no OOT test (no time column); −2: validation used for both calibration and selection |
| Calibration and scorecard (20) | 13 | Challenger ECE 0.0022, HL p 0.273; scorecard PDO with exact points; Platt folded in | −4: scorecard fails HL (p < 0.001), deciles 4 and 9 off by ~1 pp; −3: no score-band calibration table |
| Decision policy and business value (15) | 10 | Break-even from explicit costs, sensitivity 1:3–1:10, profit vs naive threshold | −3: costs are assumptions; no LGD/EAD; no capacity or pricing link |
| Fairness and compliance (15) | 10 | Age excluded, DIR, matched-risk gap, age-ablation cost, documented limits | −3: only one protected attribute; no legal review; DIR is a heuristic; ECOA reason-code wording not reviewed |
| Code quality and tests (15) | 11 | 37 tests, ruff, mypy, CI, typed config, no pickle, JSON artifacts | −2: unit coverage 52% (target 85%); −2: no Streamlit; API not load-tested |
| Documentation and reproducibility (10) | 8 | README, data dictionary, model card, technical report, validation report, limitations, traceability | −2: not reproduced from a fresh clone on a second machine; audit history not rebuilt |
| **Total** | **73 / 100** | | |

## What would move this to 90+
1. Replace the dataset with the Freddie Mac Single-Family Loan-Level Dataset (real US mortgage performance, time dimension, LGD fields). Licence terms apply: free for non-commercial academic/research use; commercial use needs a licence.
2. Fix the scorecard calibration (isotonic per score band), then re-run HL and ECE.
3. Raise unit coverage to 85% by testing the pipeline stages and CLI directly.
4. Obtain measured margins, recoveries and capacity constraints, and recompute the policy.
5. Get a legal review of the age treatment under Regulation B and of the reason-code wording.
6. Have an independent validator review `docs/validation_report.md`.
