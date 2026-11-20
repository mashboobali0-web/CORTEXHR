Model Card: Pay-Band Prediction

Task: CX-20 — Final Audit and Handover
Model version: pay-band-v1
Algorithm: Linear Regression (best evaluated candidate)
Owner: Mashboob Ali

1. Purpose

Predict expected annual fixed salary using job-related and experience-related information to support pay-band analysis.

Not for: Automatically deciding salaries, rejecting candidates or determining employee worth without human review.

2. Data

Target: "offered_annual_fixed"

Input features:

- role_id
- job_level
- prior_experience_years
- work_location
- highest_education
- skills_count
- market_index

"department_id" was excluded because it was entirely missing.

3. Method

- Train/test split: 80% / 20%
- Random state: 42
- Numeric missing values: Median imputation
- Categorical missing values: Most-frequent imputation
- Categorical encoding: OneHotEncoder
- Baseline: Average salary by role
- Candidate algorithms: Linear Regression and Gradient Boosting Regressor

4. Metrics

Model| MAE| R²
Average by Role| 115,094.237| 0.933
Linear Regression| 81,829.130| 0.965
Gradient Boosting| 136,438.539| 0.923

Best evaluated candidate: Linear Regression.

MAE represents average absolute prediction error. R² represents the proportion of target variance explained on the test set.

5. Explanations

The model uses role, job level, experience, location, education, skills count and market index to estimate salary.

Individual feature contributions have not yet been documented.

6. Fairness

The Task 18 monitoring summary reported:

- Gender pay gap: 5.72%
- Age pay gap: 77.63%
- Fairness status: REVIEW

These findings require further investigation and do not independently establish discrimination.

7. Limits and Risks

- Historical salary patterns may reproduce existing inequalities.
- Predictions depend on training-data quality.
- Market conditions and salary structures can change.
- Predictions require human review.
- MAE is not a guarantee for individual predictions.

8. Version and Owner

- Model version: pay-band-v1
- Owner: Mashboob Ali
- Evaluation: 80/20 test split
- Best evaluated candidate: Linear Regression
- MAE: 81,829.130
- R²: 0.965

Audit note: The evaluation identifies Linear Regression as the best candidate. The saved production artifact's algorithm has not been independently confirmed in this audit.