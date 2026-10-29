from pathlib import Path
import pandas as pd

# Locate the official sample file
files = list(Path(".").rglob("sample_anomaly_results.csv"))

if not files:
    raise FileNotFoundError(
        "sample_anomaly_results.csv was not found."
    )

sample_path = files[0]
df = pd.read_csv(sample_path)

# Plain-language explanations for each reason code
reason_explanations = {
    "STATISTICAL_OUTLIER":
        "This record contains a value that differs significantly from the usual pattern.",

    "PATTERN_SHIFT":
        "The recorded pattern has changed noticeably compared with the usual pattern.",

    "NO_ATTENDANCE":
        "No attendance presence was recorded for the employee during this period.",

    "LONG_UNPAID_ABSENCE":
        "The record shows an extended period of unpaid absence that needs verification.",

    "GROSS_ABOVE_NORM":
        "The recorded gross pay is higher than the expected range and needs verification.",

    "NEGATIVE_NET_PAY":
        "The calculated net pay is negative and requires a payroll calculation check.",

    "OVERTIME_ABOVE_CAP":
        "The recorded overtime exceeds the configured limit and needs verification.",

    "ZERO_PAY":
        "The recorded payment is zero and should be checked against the payroll record.",

    "GROSS_BELOW_EXPECTED":
        "The recorded gross pay is below the expected amount and needs verification.",

    "FREQUENT_LATE":
        "The record shows repeated late attendance that needs review.",

    "PF_NOT_DEDUCTED":
        "No employee provident fund deduction is recorded; check whether a deduction was required."
}

# Preserve existing reason codes and fill understandable text
df["reason_code"] = df["reason_code"].fillna("UNCLASSIFIED")

df["reason_text"] = df.apply(
    lambda row: reason_explanations.get(
        str(row["reason_code"]),
        str(row.get("reason_text", "Flag requires manual review."))
    ),
    axis=1
)

# Convert money at risk to numeric values
df["money_at_risk"] = pd.to_numeric(
    df["money_at_risk"],
    errors="coerce"
)

# Missing financial amounts are unknown, not automatically zero-risk
df["money_at_risk"] = df["money_at_risk"].clip(lower=0)

# Attendance flags do not automatically represent a financial loss
attendance_codes = [
    "NO_ATTENDANCE",
    "LONG_UNPAID_ABSENCE",
    "FREQUENT_LATE",
    "PATTERN_SHIFT"
]

attendance_mask = df["reason_code"].isin(attendance_codes)

# Do not assign unsupported monetary amounts to attendance flags
df.loc[attendance_mask, "money_at_risk"] = 0

# Preserve missing values where no defensible amount is available

# Keep only flagged records
flagged = df[
    df["flagged"].astype(str).str.upper().isin(["Y", "YES", "TRUE", "1"])
].copy()

# Rank by money at risk, highest first
flagged = flagged.sort_values(
    by="money_at_risk",
    ascending=False,
    kind="stable"
)

# Preserve the official column names and order
official_columns = list(pd.read_csv(sample_path, nrows=0).columns)
flagged = flagged[official_columns]

# Save the complete explained results
output_path = Path("task7_explained_results.csv")
flagged.to_csv(output_path, index=False)

# Save 20 rows for review
test_path = Path("task7_20_row_test.csv")
flagged.head(20).to_csv(test_path, index=False)

print("Task 7 processing completed.")
print("Total flagged rows:", len(flagged))
print("Explained results saved to:", output_path)
print("20-row review saved to:", test_path)
print("\nTop 5 flags:")
print(flagged.head().to_string(index=False))