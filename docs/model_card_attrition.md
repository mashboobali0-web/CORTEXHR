Model Card: Employee Attrition Prediction

Task: CX-20 — Final Audit and Handover
Model version: attrition-v2
Algorithm: LightGBM
Calibration: Sigmoid
Owner: Mashboob Ali

1. Purpose

Estimate employee attrition probability to help HR teams identify employees who may need additional support.

Not for: Automatically terminating employees, denying promotions or penalising employees.

2. Data

The model uses 31 features, including:

- Department and role information
- Job level and employment details
- Tenure and previous experience
- Annual fixed pay and compensation ratio
- Raises and promotions
- Performance and engagement scores
- Manager changes
- Training hours
- Attendance and overtime
- Leave records
- Department attrition rate from the prior 12 months

3. Method

- Algorithm: LightGBM
- Calibration: Sigmoid
- Model version: attrition-v2
- Evaluation: ROC-AUC, PR-AUC and Brier score
- Explanations: SHAP

4. Metrics

Calibrated production metadata:

Metric| Result
ROC-AUC| 0.6834
PR-AUC| 0.3089
Original Brier score| 0.1555
Calibrated Brier score| 0.1145

Calibration reduced the Brier score from 0.1555 to 0.1145.

Separate model comparison report:

Model| ROC-AUC| PR-AUC
Dummy Classifier| 0.4989| 0.1458
Logistic Regression| 0.7015| 0.2971
LightGBM v2| 0.6882| 0.3003

These are separate evaluation records and should not be treated as results from the same evaluation run.

5. Explanations

Leading SHAP contributors:

1. Last engagement score
2. Months since last raise
3. Manager changes in the last 12 months

Other contributors include tenure, last raise percentage and attendance rate.

SHAP importance indicates model influence, not causation.

6. Fairness

Task 18 reported:

- Gender pay gap: 5.72%
- Age pay gap: 77.63%
- Fairness status: REVIEW

These are pay audit findings, not direct measurements of attrition prediction fairness.

7. Limits and Risks

The Task 18 monitoring report recorded an overall ALERT status.

Feature| PSI| Status
Attendance rate (3 months)| 1.60366| ALERT
Last raise percentage| 0.359298| ALERT
Tenure months| 0.172907| WATCH
Annual fixed pay| 0.159992| WATCH

Distribution changes require investigation.

Attrition predictions are estimates, not certainties. HR professionals must review predictions before taking action.

8. Version and Owner

- Model version: attrition-v2
- Algorithm: LightGBM
- Calibration: Sigmoid
- Owner: Mashboob Ali
- ROC-AUC: 0.6834
- PR-AUC: 0.3089
- Calibrated Brier score: 0.1145