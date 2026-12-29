# Data dictionary

Source: Give Me Some Credit (Kaggle 2011), mirrored on OpenML (ID 45577 family). SHA-256 of the ARFF mirror is pinned in `configs/base.yaml`. Rows: 150,000 raw, 149,999 after rule R1.

| Column | Unit | Domain (observed) | Missing | Rule / treatment | Model use |
|---|---|---|---|---|---|
| SeriousDlqin2yrs | binary | 0/1 | 0 | Target. 1 = 90+ days past due or worse in the following two years, per the public dataset description | Target |
| RevolvingUtilizationOfUnsecuredLines | share of limit | ≥0; up to 50,708 | 0 | R3: values > 1 flagged (`UtilizationOver1Flag`, 3,321 rows) then capped at 1 | Yes |
| age | years | 0–109 | 0 | R1: age < 18 dropped (1 row, age 0) | **Protected; excluded from inputs** |
| NumberOfTime30-59DaysPastDueNotWorse | count | 0–98 (includes sentinel codes 96/98) | 0 | R2: 96/98 → NaN + `SentinelFlag` | Yes |
| DebtRatio | ratio | 0–329,664 | 0 | Train-fitted 99.5th percentile cap | Yes |
| MonthlyIncome | currency/month | 0–3,008,750 | 29,731 (19.8%) | NaN kept; `MonthlyIncome_missing` | Yes |
| NumberOfOpenCreditLinesAndLoans | count | 0–58 | 0 | none | Yes |
| NumberOfTimes90DaysLate | count | 0–98 (includes sentinel codes) | 0 | R2 as above | Yes |
| NumberRealEstateLoansOrLines | count | 0–54 | 0 | none | Yes |
| NumberOfTime60-89DaysPastDueNotWorse | count | 0–98 (includes sentinel codes) | 0 | R2 as above | Yes |
| NumberOfDependents | count | 0–20 | 3,924 (2.6%) | NaN kept; `NumberOfDependents_missing` | Yes |

Derived: `SentinelFlag`, `UtilizationOver1Flag`, `MonthlyIncome_missing`, `NumberOfDependents_missing`.

Deliberately not used:
* `TotalPastDue` (sum of three collinear late counts).
* `DebtToIncome` (an earlier version multiplied DebtRatio by income, which is a monetary amount, not a ratio).

## Open data-culture gaps (stated honestly)

* No field-level source system, extraction date or currency is documented in the public file.
* The sentinel meaning of 96/98 is inferred, not confirmed by the data owner. The 269 rows with a sentinel code have a default rate of 54.6%, against 6.6% for the rest. That pattern supports treating them as a special reporting state rather than as counts.
* There is no time column, so out-of-time validation is impossible.
