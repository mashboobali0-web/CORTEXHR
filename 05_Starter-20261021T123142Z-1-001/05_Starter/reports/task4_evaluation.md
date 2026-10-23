# CortexHR — Task 4: Model Evaluation

## Executive summary

The employee attrition baseline was evaluated on 2,389 employee records.
The target is whether an employee left within 12 months.

- **ROC-AUC:** 0.9705
- **PR-AUC (Average Precision):** 0.9498
- **Actual leavers:** 349
- **Employees in High-risk band:** 239
- **Actual leavers in High-risk band:** 238
- **Share of all actual leavers captured in High-risk band:** 68.19%
- **Lift versus random selection at 10%:** 6.82x

## Risk-band summary

| Risk band | Employees | Actual leavers |
|---|---:|---:|
| High — top 10% | 239 | 238 |
| Medium — next 20% | 478 | 92 |
| Low — remaining employees | 1,672 | 19 |

## What the score means

The model assigns each employee a score used to rank relative attrition risk.
ROC-AUC measures ranking ability. PR-AUC summarises the precision-recall
trade-off and should be interpreted alongside the observed leaver rate.

The calibration chart compares predicted probabilities with observed outcomes.
A score must not automatically be interpreted as a reliable individual
probability unless calibration has been adequately validated.

## Limitations and responsible use

These results are preliminary. The high scores require checks for target leakage,
feature validity, and consistency with the Task 3 preprocessing pipeline.
The evaluation may not represent performance on future employees or other periods.

Risk bands are prioritisation aids, not facts about individual employees.
HR must review relevant context with care, protect employee privacy, and use
fair, supportive human judgement. No employment decision should be made
automatically or based on a model score alone.

## Evidence

- Calibration chart: `task4_calibration.png`
- Metrics and risk-band counts: `03_evaluation_risk_bands.ipynb`

### Data Limitation
The attendance dataset covers April 2026 to September 2026,
while validation labels cover April 2025 to September 2026.

Only 42 of 150 validation employee-month records matched.
The evaluation results are therefore unreliable and require
further investigation.