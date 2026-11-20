import numpy as np
import pandas as pd

from pathlib import Path


# ==========================================
# CORTEXHR TASK 18 - PSI MONITORING
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

REFERENCE_FILE = next(
    (BASE_DIR.parent.parent).rglob("attrition_dataset.csv")
)

CURRENT_FILE = (
    BASE_DIR / "reports" / "attrition_explanations_all.csv"
)

OUTPUT_DIR = BASE_DIR / "reports"
OUTPUT_DIR.mkdir(exist_ok=True)


FEATURES = [
    "tenure_months",
    "total_experience_years",
    "annual_fixed_pay",
    "comp_ratio",
    "last_raise_pct",
    "attendance_rate_3m",
    "late_arrivals_3m",
    "avg_overtime_hours_per_month_3m",
]


# ==========================================
# LOAD DATA
# ==========================================

reference = pd.read_csv(REFERENCE_FILE)
current = pd.read_csv(CURRENT_FILE)

print("REFERENCE DATA:", reference.shape)
print("CURRENT DATA:", current.shape)


# ==========================================
# PSI FUNCTION
# ==========================================

def calculate_psi(reference_data, current_data):

    reference_data = pd.to_numeric(
        reference_data, errors="coerce"
    )

    current_data = pd.to_numeric(
        current_data, errors="coerce"
    )

    valid_reference = reference_data.dropna()

    if valid_reference.empty:
        raise ValueError("Reference feature has no valid values.")

    quantiles = np.linspace(0, 1, 11)

    edges = np.unique(
        np.quantile(valid_reference, quantiles)
    )

    if len(edges) < 2:
        edges = np.array([
            valid_reference.min() - 1,
            valid_reference.max() + 1
        ])

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_bins = pd.cut(
        reference_data,
        bins=edges,
        include_lowest=True
    )

    cur_bins = pd.cut(
        current_data,
        bins=edges,
        include_lowest=True
    )

    categories = list(ref_bins.cat.categories)

    ref_counts = ref_bins.value_counts(
        sort=False
    ).reindex(categories, fill_value=0)

    cur_counts = cur_bins.value_counts(
        sort=False
    ).reindex(categories, fill_value=0)

    ref_counts = pd.concat([
        ref_counts,
        pd.Series({"MISSING": reference_data.isna().sum()})
    ])

    cur_counts = pd.concat([
        cur_counts,
        pd.Series({"MISSING": current_data.isna().sum()})
    ])

    ref_pct = ref_counts / len(reference_data)
    cur_pct = cur_counts / len(current_data)

    epsilon = 0.000001

    psi = np.sum(
        (cur_pct - ref_pct)
        * np.log(
            (cur_pct + epsilon)
            / (ref_pct + epsilon)
        )
    )

    return float(psi)


# ==========================================
# MONITOR ALL 8 FEATURES
# ==========================================

results = []

for feature in FEATURES:

    psi_value = calculate_psi(
        reference[feature],
        current[feature]
    )

    if psi_value < 0.10:
        status = "OK"

    elif psi_value <= 0.25:
        status = "WATCH"

    else:
        status = "ALERT"

    results.append({
        "feature": feature,
        "psi": round(psi_value, 6),
        "reference_missing": int(
            reference[feature].isna().sum()
        ),
        "current_missing": int(
            current[feature].isna().sum()
        ),
        "status": status
    })

    print(
        f"{feature}: PSI={psi_value:.6f} | {status}"
    )


# ==========================================
# SAVE REPORT
# ==========================================

report = pd.DataFrame(results)

output_file = OUTPUT_DIR / "task18_psi_report.csv"

report.to_csv(output_file, index=False)

print("\n===== TASK 18 PSI REPORT =====")

print(report.to_string(index=False))

print("\nReport saved:", output_file)

# ==========================================
# TASK 18 - FAIRNESS MONITORING
# ==========================================

print("\n===== FAIRNESS MONITORING =====")

ROOT_DIR = BASE_DIR.parent.parent

# ------------------------------------------
# 1. TASK 12 RESUME FAIRNESS
# ------------------------------------------

resume_file = ROOT_DIR / "task12_fairness_after.csv"

resume_df = pd.read_csv(resume_file)

print("\nTASK 12 RESUME FAIRNESS")

resume_gap = pd.to_numeric(
    resume_df["score_gap"],
    errors="coerce"
).dropna()

resume_summary = {
    "total_comparisons": len(resume_df),
    "unique_pairs": int(resume_df["pair_id"].nunique()),
    "average_score_gap": float(resume_gap.mean()),
    "maximum_score_gap": float(resume_gap.max()),
    "different_scores": int((resume_gap > 0.0001).sum())
}

print(resume_summary)


# ------------------------------------------
# 2. TASK 15 SALARY FAIRNESS
# ------------------------------------------

salary_file = next(
    ROOT_DIR.rglob("salary_training.csv")
)

protected_file = next(
    ROOT_DIR.rglob("unlock_CX-15_protected_attributes.csv")
)

salary = pd.read_csv(salary_file)
protected = pd.read_csv(protected_file)

# Select salary hire records

protected_salary = protected[
    protected["record_type"] == "salary_hire"
].copy()

protected_salary = protected_salary.rename(
    columns={"person_ref": "hire_id"}
)

# Merge salary and protected attributes

salary["hire_id"] = salary["hire_id"].astype(str).str.strip()

protected_salary["hire_id"] = (
    protected_salary["hire_id"].astype(str).str.strip()
)

fairness_df = salary.merge(
    protected_salary[
        ["hire_id", "gender", "age_band"]
    ],
    on="hire_id",
    how="inner",
    validate="one_to_one"
)

print("\nFAIRNESS DATASET:", fairness_df.shape)


# ------------------------------------------
# 3. GENDER PAY GAP
# ------------------------------------------
gender_report = fairness_df.groupby(
"gender"
)["offered_annual_fixed"].agg(
["count", "mean", "median"]
)

highest_gender_salary = gender_report["mean"].max()
lowest_gender_salary = gender_report["mean"].min()

gender_gap = (
highest_gender_salary - lowest_gender_salary
)

gender_gap_percentage = (
(gender_gap / highest_gender_salary) * 100
if highest_gender_salary > 0 else 0
)

print("\nGENDER PAY GAP")
print(gender_report.round(2))

print("Absolute gender gap:", round(gender_gap, 2))
print("Gender gap percentage:", round(gender_gap_percentage, 2), "%")


# ------------------------------------------
# 4. AGE PAY GAP
# ------------------------------------------



age_report = fairness_df.groupby(
"age_band"
)["offered_annual_fixed"].agg(
["count", "mean", "median"]
)

highest_age_salary = age_report["mean"].max()
lowest_age_salary = age_report["mean"].min()

age_gap = (
highest_age_salary - lowest_age_salary
)

age_gap_percentage = (
(age_gap / highest_age_salary) * 100
if highest_age_salary > 0 else 0
)

print("\nAGE PAY GAP")
print(age_report.round(2))

print("Absolute age gap:", round(age_gap, 2))
print("Age gap percentage:", round(age_gap_percentage, 2), "%")


# ------------------------------------------
# 5. SAVE FAIRNESS REPORTS
# ------------------------------------------

gender_report.to_csv(
    OUTPUT_DIR / "task18_gender_fairness.csv"
)

age_report.to_csv(
    OUTPUT_DIR / "task18_age_fairness.csv"
)


# ------------------------------------------
# 6. COMBINED MONITORING SUMMARY
# ------------------------------------------

import json

overall_status = (
    "ALERT"
    if "ALERT" in report["status"].values
    else "WATCH"
    if "WATCH" in report["status"].values
    else "OK"
)

gender_gap_percentage = (
    gender_gap / gender_report["mean"].max()
) * 100

age_gap_percentage = (
    age_gap / age_report["mean"].max()
) * 100

monitoring_summary = {
    "overall_status": overall_status,
    "psi_alerts": int(
        (report["status"] == "ALERT").sum()
    ),
    "psi_warnings": int(
        (report["status"] == "WATCH").sum()
    ),
    "resume_fairness": resume_summary,
    "gender_pay_gap": round(float(gender_gap), 2),
    "gender_pay_gap_percentage": round(float(gender_gap_percentage), 2),
    "age_pay_gap": round(float(age_gap), 2),
    "age_pay_gap_percentage": round(float(age_gap_percentage), 2),
    "fairness_status": "REVIEW"
}

summary_file = (
    OUTPUT_DIR / "task18_monitoring_summary.json"
)

with open(summary_file, "w") as f:
    json.dump(monitoring_summary, f, indent=4)

print("\n===== FINAL MONITORING SUMMARY =====")

print(json.dumps(monitoring_summary, indent=4))

print("\nTASK 18 FAIRNESS MONITORING COMPLETED!")
