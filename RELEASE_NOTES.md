CortexHR — Release Notes

Version 1.0.0

Project: CortexHR — AI-Powered HR Insights Platform
Developer: Mashboob Ali
Release: v1.0.0

1. Overview

CortexHR is an AI-powered HR analytics platform designed to support workforce insights, employee attrition analysis, anomaly detection, resume screening and workforce forecasting.

The system combines machine learning models, a FastAPI backend and a Streamlit dashboard.

2. Included Features

Attrition Prediction

- LightGBM-based attrition prediction.
- Sigmoid probability calibration.
- SHAP-based feature explanations.
- Employee risk categorisation.

Attendance Anomaly Detection

- Isolation Forest-based anomaly detection.
- Monthly attendance feature engineering.
- Anomaly scores and reason codes.

Payroll Anomaly Detection

- Isolation Forest-based payroll anomaly detection.
- Payroll ratio features.
- Duplicate and negative net-pay checks.
- Money-at-risk information.

Pay-Band Prediction

- Salary prediction using job-related features.
- Linear Regression achieved the best evaluation results among the tested candidates.
- MAE: 81,829.130.
- R²: 0.965.

Resume Screener

- Resume ranking against job descriptions.
- TF-IDF-based similarity.
- Twin-resume fairness testing.

HR Assistant

- HR chatbot interface.
- Session-based conversation support.

Workforce Forecasting

- Headcount and exit forecasting.
- Forecast intervals and historical backtesting.

User Interface and API

- FastAPI backend.
- Streamlit Insights Console.
- Health and prediction endpoints.

3. Deployment

Public Streamlit Dashboard:
https://aby7tcahj7nwxdfl7ztgoy.streamlit.app/

Live API:
https://cortexhr-api-p3am.onrender.com

4. Known Limitations

- Attrition predictions are estimates, not certainties.
- Attendance and payroll anomalies require human investigation.
- Pay-band predictions may reflect historical salary inequalities.
- Monitoring identified distribution drift requiring attention.
- Payroll production evaluation metrics are not documented in the available evidence.
- Model performance may change when incoming data distributions change.
- Fairness audits do not establish that the entire platform is free from bias.

5. Monitoring and Responsible Use

- Monitor feature distribution changes.
- Review fairness audit findings.
- Investigate unusual predictions.
- Keep human review in the decision-making process.
- Avoid using model predictions as the sole basis for employment decisions.

6. Not Included

- Fully autonomous HR decision-making.
- Guaranteed prediction accuracy.
- Automatic employee termination or salary deductions.
- Proof of fraud or employee misconduct from anomaly flags.

7. Future Improvements

- Improve attrition prediction performance.
- Investigate fairness and pay-gap findings.
- Address attendance data drift.
- Improve payroll evaluation and validation.
- Expand model monitoring and documentation.
- Improve forecasting with additional workforce information.

8. Release Status

This document describes the intended CortexHR v1.0.0 release scope.

The Git tag and final release validation must be completed before declaring the release finalized.