Model Card: Payroll Anomaly Detection

Task: CX-20 — Final Audit and Handover
Model artifact: "payroll_isolation_forest.joblib"
Algorithm: Isolation Forest
Owner: Mashboob Ali

1. Purpose

Identify unusual payroll transactions and potential payroll mistakes so HR and finance teams can investigate them.

Not for: Automatically withholding salaries, making deductions or accusing employees of payroll fraud.

2. Data

The model uses payroll-related monthly features generated through "payroll_monthly_features".

The project includes:

- Deduction ratio
- Net pay ratio
- Net pay difference
- Payroll consistency indicators

It also includes rule-based checks for duplicate payroll records and negative net pay.

The exact dataset row count and date range are not documented in the collected evidence.

3. Method

- Algorithm: Isolation Forest
- Feature engineering: "payroll_monthly_features"
- Model artifact: "payroll_isolation_forest.joblib"
- Production endpoint: "POST /v1/anomaly/payroll"

4. Metrics

A final numerical precision, recall or F1-score for the production payroll model has not been established in the collected evidence.

No unsupported performance figures are reported.

5. Explanations

The API provides:

- Anomaly score
- Flagged status
- Reason code
- Reason text
- Money at risk
- Model version

Rule-based checks help identify duplicate records and negative net pay.

6. Fairness

Payroll anomalies should be reviewed consistently across employees and groups.

The Task 18 audit reported:

- Gender pay gap: 5.72%
- Age pay gap: 77.63%
- Fairness status: REVIEW

These are pay audit findings, not direct measurements of payroll anomaly detector fairness.

7. Limits and Risks

- Incorrect payroll input can produce false flags.
- Legitimate payroll adjustments may appear unusual.
- An anomaly does not establish fraud or intent.
- Payroll rules must reflect current organisational policies.
- Financial flags require human verification before corrective action.

8. Version and Owner

- Artifact: "payroll_isolation_forest.joblib"
- Algorithm: Isolation Forest
- Owner: Mashboob Ali
- Production endpoint: "/v1/anomaly/payroll"
- Evaluation status: Numerical production metrics not documented in available evidence.