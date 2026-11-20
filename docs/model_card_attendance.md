Model Card: Attendance Anomaly Detection

Task: CX-20 — Final Audit and Handover
Model artifact: "attendance_pipeline.joblib"
Method: Isolation Forest-based anomaly detection
Owner: Mashboob Ali

1. Purpose

Identify unusual employee attendance patterns so HR teams can investigate potential attendance irregularities.

Not for: Automatically penalising employees, deducting salaries or treating an anomaly as proof of misconduct.

2. Data

The model uses monthly attendance features generated through "attendance_monthly_features".

The exact final feature list, dataset row count and date range are not documented in the collected evidence.

3. Method

- Anomaly detection: Isolation Forest
- Contamination setting: approximately 3%
- Feature engineering: "attendance_monthly_features"
- Model artifact: "attendance_pipeline.joblib"
- Production endpoint: "POST /v1/anomaly/attendance"

4. Metrics

Task 5 baseline comparison:

Metric| Result
Precision| Approximately 0.40
Recall| Approximately 0.59

These are baseline comparison results, not confirmed final production-model metrics.

5. Explanations

The API provides:

- Anomaly score
- Flagged status
- Reason code
- Reason text
- Model version

6. Fairness

Unusual attendance may result from legitimate circumstances, including approved leave and flexible working arrangements.

Complete group-specific attendance fairness measurements are not documented in the collected evidence.

7. Limits and Risks

- An anomaly is not proof of misconduct.
- Incorrect attendance records can create false flags.
- Legitimate working patterns may appear unusual.
- Distribution changes can affect model performance.

Task 18 identified attendance-rate drift:

Attendance rate (3 months): PSI = 1.60366 — ALERT

This requires investigation before relying heavily on attendance predictions.

8. Version and Owner

- Artifact: "attendance_pipeline.joblib"
- Method: Isolation Forest-based anomaly detection
- Contamination: approximately 3%
- Owner: Mashboob Ali
- Evaluation evidence: Task 5 baseline comparison
- Production endpoint: "/v1/anomaly/attendance"