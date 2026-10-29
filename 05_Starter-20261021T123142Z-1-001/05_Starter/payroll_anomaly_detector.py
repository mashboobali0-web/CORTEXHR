import pandas as pd
import numpy as np
from pathlib import Path

# 1. Locate the payroll dataset
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR
    / "mock_services"
    / "mock_data"
    / "payslips.csv"
)

# 2. Load the dataset
df = pd.read_csv(DATA_PATH)

# 3. Display the first five rows
print("\n--- First Five Rows ---")
print(df.head())

# 4. Display column names
print("\n--- Column Names ---")
print(df.columns.tolist())

# 5. Display dataset size
print("\n--- Dataset Shape ---")
print(df.shape)

# 6. Check missing values
print("\n--- Missing Values ---")
print(df.isnull().sum())

# 7. Display data types
print("\n--- Data Types ---")
print(df.dtypes)

# ==========================================
# STEP 2: CREATE PAYROLL RATIO FEATURES
# ==========================================

# Calculate deductions as a proportion of gross pay
df["deduction_ratio"] = np.where(
    df["gross_pay"] > 0,
    df["total_deductions"] / df["gross_pay"],
    np.nan
)

# Calculate net pay as a proportion of gross pay
df["net_ratio"] = np.where(
    df["gross_pay"] > 0,
    df["net_pay"] / df["gross_pay"],
    np.nan
)

# Calculate gross pay minus deductions
df["calculated_net_pay"] = (
    df["gross_pay"] - df["total_deductions"]
)

# Calculate the difference between reported and calculated net pay
df["net_pay_difference"] = (
    df["net_pay"] - df["calculated_net_pay"]
)

# Display the new features
print("\n--- Payroll Ratio Features ---")

print(
    df[
        [
            "gross_pay",
            "total_deductions",
            "net_pay",
            "deduction_ratio",
            "net_ratio",
            "net_pay_difference"
        ]
    ].head(10)
)

# Display basic statistics
print("\n--- Ratio Feature Statistics ---")
print(df[["deduction_ratio", "net_ratio"]].describe())

# ==========================================
# STEP 3: PAYROLL ERROR DETECTION RULES
# ==========================================

# Rule 1: Detect duplicate payroll records
df["duplicate_payment"] = df.duplicated(
    subset=["employee_id", "period_start", "period_end"],
    keep=False
)

# Rule 2: Detect negative net pay
df["negative_net_pay"] = df["net_pay"] < 0

# Rule 3: Detect zero net pay
df["zero_net_pay"] = df["net_pay"] == 0

# Rule 4: Detect unusually high overtime pay
df["overtime_spike"] = (
    (df["overtime_hours"] > 80)
    if "overtime_hours" in df.columns
    else False
)

# Rule 5: Detect unusually high deductions
df["high_deductions"] = (
    (df["total_deductions"] > df["gross_pay"])
    if "total_deductions" in df.columns
    and "gross_pay" in df.columns
    else False
)

# Rule 6: Detect negative gross pay
df["negative_gross_pay"] = df["gross_pay"] < 0



# Display rule counts
print("\n--- Payroll Rule Results ---")

print(
    "Duplicate payment records:",
    df["duplicate_payment"].sum()
)

print(
    "Negative net pay records:",
    df["negative_net_pay"].sum()
)

print(
    "Zero net pay records:",
    df["zero_net_pay"].sum()
)
# Display additional rule counts
print("\n--- Additional Payroll Rule Results ---")

print("Overtime spike records:",
       df["overtime_spike"].sum()
       )
print("High deduction records:", df["high_deductions"].sum())
print("Negative gross pay records:", df["negative_gross_pay"].sum())

print("\n-- END OF ADDITIONAL RULES ---")
# Display records flagged by rules
print("\n--- Suspicious Payroll Records ---")

# Combine all rule-based anomaly flags
suspicious_records = df[
    df["duplicate_payment"]
    | df["negative_net_pay"]
    | df["zero_net_pay"]
    | df["overtime_spike"]
    | df["high_deductions"]
    | df["negative_gross_pay"]
]

print("\n--- Suspicious Payroll Records ---")
print("Total suspicious records:", len(suspicious_records))

print(
    suspicious_records[
        [
            "run_id",
            "employee_id",
            "gross_pay",
            "total_deductions",
            "net_pay",
            "duplicate_payment",
            "negative_net_pay",
            "zero_net_pay",
            "overtime_spike",
            "high_deductions",
            "negative_gross_pay",
        ]
    ].head(20)
)
# ==========================================
# STEP 4: ISOLATION FOREST ANOMALY DETECTOR
# ==========================================

from sklearn.ensemble import IsolationForest

# Select numerical features for anomaly detection
features = [
    "deduction_ratio",
    "net_ratio",
    "net_pay_difference"
]

X = df[features].replace(
    [np.inf, -np.inf], np.nan
)

# Handle any missing values in the features
X = X.fillna(X.median()).fillna(0)

# Train the model without using error labels
model = IsolationForest(
    n_estimators=100,
    contamination="auto",
    random_state=42
)

model.fit(X)

# Predict anomalies: -1 means anomaly, 1 means normal
df["model_anomaly"] = model.predict(X) == -1

# Combine model flags with rule flags
df["combined_flag"] = (
    df["model_anomaly"]
    | df["duplicate_payment"]
    | df["negative_net_pay"]
    | df["zero_net_pay"]
)

# Display results
print("\n--- Isolation Forest Results ---")

print(
    "Model anomalies detected:",
    df["model_anomaly"].sum()
)

print(
    "Combined suspicious records:",
    df["combined_flag"].sum()
)

print("\n--- First 10 Flagged Records ---")

print(
    df.loc[
        df["combined_flag"],
        [
            "run_id",
            "employee_id",
            "gross_pay",
            "total_deductions",
            "net_pay",
            "deduction_ratio",
            "net_ratio",
            "model_anomaly",
            "combined_flag"
        ]
    ].head(10)
)

# ==========================================
# STEP 5: INSPECT PAYROLL VALIDATION LABELS
# ==========================================

from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

LABEL_PATH = (
    BASE_DIR.parent.parent
    / "04_Validation_Vault"
    / "unlock_CX-06_payroll_anomaly_labels.csv"
)

# Read the CSV file
labels = pd.read_csv(LABEL_PATH)

# Clean column names
labels.columns = labels.columns.str.strip()

# Display actual column names
print("\n--- Validation Columns ---")
print(labels.columns.tolist())

# Display total records
print("\n--- Total Labeled Records ---")
print(len(labels))

# Display first five records
print("\n--- First Five Validation Records ---")
print(labels.head().to_string(index=False))

# Display missing values
print("\n--- Missing Values ---")
print(labels.isnull().sum())

# Check whether error_type exists

print("\n--- Payroll Error Types ---")
print(labels["anomaly_type"].value_counts())

print("\n--- Unique Error Types ---")
print(labels["anomaly_type"].unique())

# STEP 6: SAVE PAYROLL ANOMALY RESULTS

from pathlib import Path

OUTPUT_PATH = BASE_DIR / "payroll_anomaly_results.csv"

# Save all payroll records with their detection flags
df.to_csv(OUTPUT_PATH, index=False)

print("\n--- Payroll Results Saved ---")
print(f"File saved to: {OUTPUT_PATH}")
print(f"Total payroll records: {len(df)}")
print(f"Flagged payroll records: {df['combined_flag'].sum()}")

# STEP 7: CHECK VALIDATION LABEL MATCHING

print("\n--- Validation Matching Check ---")

print("Payroll data columns:")
print(df.columns.tolist())

print("\nValidation label columns:")
print(labels.columns.tolist())

print("\nPayroll records:", len(df))
print("Validation records:", len(labels))

print("\nValidation label types:")
print(labels["anomaly_type"].value_counts())

# STEP 8: INSPECT VALIDATION LABEL STRUCTURE

print("\n--- VALIDATION LABEL SAMPLE ---")
print(labels.head(10).to_string(index=False))

print("\n--- PAYROLL DATA SAMPLE ---")
print(df.head(5).to_string(index=False))

print("\n--- POSSIBLE MATCHING COLUMNS ---")
for col in df.columns:
    if col in labels.columns:
        print("Common column:", col)


# STEP 9: INSPECT PAYROLL AND VALIDATION IDS

print("\n--- PAYROLL COLUMN NAMES ---")
print(df.columns.tolist())

print("\n--- VALIDATION COLUMN NAMES ---")
print(labels.columns.tolist())

print("\n--- PAYROLL SAMPLE IDS ---")
print(df["run_id"].head(10).tolist())

print("\n--- VALIDATION SAMPLE IDS ---")
print(labels["payroll_item_id"].head(10).tolist())

print("\n--- PAYROLL ID FORMAT ---")
print(df["run_id"].dtype)

print("\n--- VALIDATION ID FORMAT ---")
print(labels["payroll_item_id"].dtype)


# STEP 10: INSPECT PAYROLL RECORD IDENTIFIERS

print("\n--- PAYROLL FIRST 10 ROWS ---")
print(
    df[
        ["run_id", "employee_id", "period_start", "period_end"]
    ].head(10).to_string(index=False)
)

print("\n--- VALIDATION FIRST 10 ROWS ---")
print(labels.head(10).to_string(index=False))

print("\n--- PAYROLL DATA SHAPE ---")
print(df.shape)

print("\n--- VALIDATION DATA SHAPE ---")
print(labels.shape)

print("\n--- PAYROLL UNIQUE RUN IDS ---")
print(df["run_id"].nunique())

print("\n--- VALIDATION ANOMALY COUNTS ---")
print(labels["anomaly_type"].value_counts())

# STEP 11: SEARCH FOR VALIDATION IDs

print("\n--- SEARCH VALIDATION IDS IN PAYROLL DATA ---")

validation_ids = labels["payroll_item_id"].astype(str)

for column in df.columns:
    values = df[column].astype(str)
    matches = values.isin(validation_ids).sum()

    if matches > 0:
        print(f"{column}: {matches} matching records")

print("\n--- VALIDATION ID EXAMPLES ---")
print(validation_ids.head(10).tolist())

print("\n--- PAYROLL COLUMN NAMES ---")
print(df.columns.tolist())

print("\n--- VALIDATION MATCH CHECK ---")

print(
    "Payroll records:",
    len(df)
)

print(
    "Validation records:",
    len(labels)
)

print(
    "Payroll columns:",
    df.columns.tolist()
)

print(
    "Validation columns:",
    labels.columns.tolist()
)

print("\n--- CHECK PAYROLL ITEM ID ---")

print(
    "Does payroll contain payroll_item_id?",
    "payroll_item_id" in df.columns
)

print("\n--- CHECK POSSIBLE ID MATCHES ---")

if "payroll_item_id" in df.columns:
    print(
        "Matching IDs:",
        df["payroll_item_id"].isin(
            labels["payroll_item_id"]
        ).sum()
    )

elif "run_id" in df.columns:
    print(
        "Payroll run IDs:",
        df["run_id"].nunique()
    )

    print(
        "Validation IDs:",
        labels["payroll_item_id"].nunique()
    )
    print("\n--- INVESTIGATE VALIDATION ID MAPPING ---")

print("\nPayroll run IDs:")
print(df["run_id"].unique())

print("\nValidation ID examples:")
print(labels["payroll_item_id"].head(15).tolist())

print("\nValidation anomaly types:")
print(labels["anomaly_type"].value_counts())

print("\nPayroll employee ID examples:")
print(df["employee_id"].head(10).tolist())

print("\nPayroll date examples:")
print(df[["period_start", "period_end"]].head(10))

print("\nPayroll sample:")
print(
    df[
        [
            "run_id",
            "employee_id",
            "period_start",
            "period_end",
            "gross_pay",
            "total_deductions",
            "net_pay"
        ]
    ].head(10).to_string(index=False)

)

print("\n--- PAYROLL RESULT COLUMNS ---")
print(df.columns.tolist())

print("\n--- PAYROLL RESULT SAMPLE ---")
print(df.head(5).to_string(index=False))

print("\n--- VALIDATION LABEL COLUMNS ---")
print(labels.columns.tolist())

print("\n--- VALIDATION LABEL SAMPLE ---")
print(labels.head(5).to_string(index=False))

print("\n--- PAYROLL ID EXAMPLES ---")
print(df["run_id"].head(10).tolist())

print("\n--- VALIDATION ID EXAMPLES ---")
print(labels["payroll_item_id"].head(10).tolist())

from pathlib import Path
import pandas as pd

# Find the project root automatically
ROOT = Path.cwd()

while ROOT.name != "cortexhr" and ROOT.parent != ROOT:
    ROOT = ROOT.parent

if ROOT.name != "cortexhr":
    ROOT = Path(__file__).resolve().parents[2]

# Find the required CSV files
payroll_files = list(ROOT.rglob("payroll_anomaly_results.csv"))
label_files = list(ROOT.rglob("unlock_CX-06_payroll_anomaly_labels.csv"))

print("\n--- FILE SEARCH RESULTS ---")
print("Project root:", ROOT)
print("Payroll files found:", payroll_files)
print("Label files found:", label_files)

if payroll_files and label_files:
    payroll = pd.read_csv(payroll_files[0])
    labels = pd.read_csv(label_files[0])

    # Clean column names
    payroll.columns = payroll.columns.str.strip()
    labels.columns = labels.columns.str.strip()

    print("\n--- PAYROLL COLUMNS ---")
    print(payroll.columns.tolist())

    print("\n--- VALIDATION COLUMNS ---")
    print(labels.columns.tolist())

    print("\n--- PAYROLL SHAPE ---")
    print(payroll.shape)

    print("\n--- VALIDATION SHAPE ---")
    print(labels.shape)

    # Check whether payroll_item_id exists
    if "payroll_item_id" in payroll.columns:
        print("\npayroll_item_id is available in payroll data.")
    else:
        print("\npayroll_item_id is missing from payroll data.")

    # TASK 6: DIAGNOSE PAYROLL AND VALIDATION ID MAPPING

print("\n--- TASK 6: ID MAPPING DIAGNOSTIC ---")

if payroll_files and label_files:
    print("\nPayroll columns:")
    print(payroll.columns.tolist())

    print("\nValidation columns:")
    print(labels.columns.tolist())

    print("\nPayroll row count:", len(payroll))
    print("Validation row count:", len(labels))

    print("\nPayroll sample IDs:")
    print(payroll["employee_id"].head(10).tolist())

    print("\nValidation sample IDs:")
    print(labels["payroll_item_id"].head(10).tolist())

    print("\nValidation anomaly counts:")
    print(labels["anomaly_type"].value_counts())

    print("\nPayroll duplicate employee-period rows:")
    print(
        payroll.duplicated(
            subset=["employee_id", "period_start", "period_end"],
            keep=False
        ).sum()
    )

    print("\nDiagnostic completed.")
    print("Do not calculate validation metrics until ID mapping is established.")

else:
    print("Payroll or validation file is missing.")


print("\n--- PAYROLL ID MAPPING DIAGNOSTIC ---")

print("Payroll columns:")
print(payroll.columns.tolist())

print("\nValidation columns:")
print(labels.columns.tolist())

print("\nPayroll sample:")
print(payroll.head(10).to_string(index=False))

print("\nValidation sample:")
print(labels.head(10).to_string(index=False))

print("\nPayroll row count:", len(payroll))
print("Validation row count:", len(labels))

print("\nPayroll employee IDs:")
print(payroll["employee_id"].head(10).tolist())

print("\nValidation anomaly types:")
print(labels["anomaly_type"].value_counts())

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

source_path = (
    ROOT
    / "03_Data-20261021T123140Z-1-001"
    / "03_Data"
    / "csv"
    / "payroll_monthly_features.csv"
)

print("Project root:", ROOT)
print("File path:", source_path)

print("File exists:", source_path.exists())

if source_path.exists():
    source = pd.read_csv(source_path)

    print("\nSource shape:", source.shape)
    print("\nSource columns:")
    print(source.columns.tolist())
    print("Source file:", source_path.name)

    print("\nPayroll item ID examples:")
    print(source["payroll_item_id"].head(10).tolist())
else:
    print("ERROR: Payroll source file not found.")


print("\n--- PAYROLL ID MAPPING CHECK ---")

# Check the IDs available in the source dataset
print("\nSource payroll item IDs:")
print(source["payroll_item_id"].head(10).tolist())

# Check whether the validation labels contain matching IDs
if "labels" in globals():
    print("\nValidation label columns:")
    print(labels.columns.tolist())

    if "payroll_item_id" in labels.columns:
        print("\nValidation payroll item IDs:")
        print(labels["payroll_item_id"].head(10).tolist())

        matches = source["payroll_item_id"].isin(
            labels["payroll_item_id"]
        ).sum()

        print("\nMatching payroll item IDs:", matches)

    else:
        print(
            "\nThe validation labels do not contain "
            "a payroll_item_id column."
        )
else:
    print("\nValidation labels are not loaded.")    


print("\n--- PAYROLL ANOMALY VALIDATION ---")

# Merge predictions with validation labels
validation = labels.merge(
    source[["payroll_item_id"]],
    on="payroll_item_id",
    how="inner"
)

print("Validation rows matched:", len(validation))
print("\nValidation anomaly types:")
print(validation["anomaly_type"].value_counts())

print("\nValidation data is ready for evaluation.")

# TASK 7: MAP PAYROLL RESULTS TO VALIDATION LABELS

print("\n--- PAYROLL RESULT VALIDATION ---")

# STEP 7: PAYROLL RESULT VALIDATION

print("\n--- PAYROLL RESULT VALIDATION ---")

# Check required columns
required_source = {
    "payroll_item_id",
    "run_id",
    "employee_id"
}

required_results = {
    "run_id",
    "employee_id",
    "combined_flag"
}

required_labels = {
    "payroll_item_id",
    "anomaly_type"
}

# Check whether all required columns exist
if (
    required_source.issubset(source.columns)
    and required_results.issubset(df.columns)
    and required_labels.issubset(labels.columns)
):

    # Create a mapping from payroll records to payroll item IDs
    id_map = (
        source[
            ["payroll_item_id", "run_id", "employee_id"]
        ]
        .drop_duplicates()
    )

    # Check that detection results have unique run and employee pairs
    duplicate_results = df.duplicated(
        subset=["run_id", "employee_id"],
        keep=False
    )

    if duplicate_results.any():
        print("\nDuplicate run_id and employee_id pairs in results:")
        print(
            df.loc[duplicate_results, ["run_id", "employee_id"]]
            .sort_values(["run_id", "employee_id"])
            .head(20)
        )

        raise ValueError(
            "Detection results contain duplicate run_id and "
            "employee_id pairs. Check the results before merging."
        )

    # Attach payroll item IDs to detection results.
    # One detection result may correspond to multiple payroll items.
    results_with_ids = df.merge(
        id_map,
        on=["run_id", "employee_id"],
        how="left",
        validate="one_to_many"
    )
    # Diagnose payroll ID mapping

    print("\n--- PAYROLL ID MAPPING CHECK ---")

    print("Source payroll rows:", len(source))
    print("ID mapping rows:", len(id_map))
    print("Detection result rows:", len(df))

    print(
     "Results with mapped payroll IDs:",
    results_with_ids["payroll_item_id"].notna().sum()
    )

    print(
    "Results without mapped payroll IDs:",
    results_with_ids["payroll_item_id"].isna().sum()
    )

    print("\nSample detection results:")
    print(df[["run_id", "employee_id"]].head(10).to_string(index=False))

    print("\nSample payroll ID mapping:")
    print(id_map.head(10).to_string(index=False))
    print("\n--- CHECK DUPLICATE PAYROLL IDS ---")

    print(
    "Duplicate payroll IDs in source:",
    source["payroll_item_id"].duplicated().sum()
    )

    print(
    "Duplicate payroll IDs in mapping:",
    id_map["payroll_item_id"].duplicated().sum()
    )

    print(
    "Duplicate run_id and employee_id pairs:",
    df.duplicated(
    subset=["run_id", "employee_id"]
    ).sum()
    )

    print("\nDetection result shape:", df.shape)
    print("Mapped result shape:", results_with_ids.shape)

    print("\n--- END OF DIAGNOSTICS ---")

    

    # Check for duplicate validation labels
    duplicate_labels = labels["payroll_item_id"].duplicated(
        keep=False
    )

    if duplicate_labels.any():
        print("\nDuplicate payroll_item_id values in validation labels:")
        print(
            labels.loc[
                duplicate_labels,
                ["payroll_item_id", "anomaly_type"]
            ].head(20)
        )

        raise ValueError(
            "Validation labels contain duplicate payroll_item_id "
            "values. Resolve them before evaluating the results."
        )

    # Match detection results with validation labels
    evaluation = results_with_ids.merge(
        labels[["payroll_item_id", "anomaly_type"]],
        on="payroll_item_id",
        how="inner",
        validate="many_to_one"
    )

    # Display validation results
    print(
        "\nValidation records matched:",
        len(evaluation)
    )

    print("\nValidation anomaly types:")

    print(
        evaluation["anomaly_type"].value_counts(dropna=False)
    )

    print("\nPayroll result validation completed.")

else:
    print("\nERROR: One or more required columns are missing.")

    print("\nSource columns:")
    print(source.columns.tolist())

    print("\nDetection result columns:")
    print(df.columns.tolist())

    print("\nValidation label columns:")
    print(labels.columns.tolist())

#  MATCH DETECTION RESULTS WITH VALIDATION LABELS

print("\n--- PAYROLL RESULT VALIDATION ---")

# Create copies to preserve the original data
results_eval = results_with_ids.copy()
labels_eval = labels.copy()

# Standardize payroll item IDs
results_eval["payroll_item_id"] = (
    results_eval["payroll_item_id"]
    .astype("string")
    .str.strip()
)

labels_eval["payroll_item_id"] = (
    labels_eval["payroll_item_id"]
    .astype("string")
    .str.strip()
)

# Remove missing IDs from matching
results_eval = results_eval.dropna(
    subset=["payroll_item_id"]
)

labels_eval = labels_eval.dropna(
    subset=["payroll_item_id"]
)

# Check validation IDs that are missing from detection results
result_ids = set(results_eval["payroll_item_id"])
label_ids = set(labels_eval["payroll_item_id"])

unmatched_ids = label_ids - result_ids

print("Unique detection result IDs:", len(result_ids))
print("Unique validation label IDs:", len(label_ids))
print("Unmatched validation IDs:", len(unmatched_ids))

if unmatched_ids:
    print("\nSample unmatched validation IDs:")
    print(sorted(unmatched_ids)[:20])
print("\n--- UNMATCHED ID DIAGNOSTIC ---")

print("Total unmatched IDs:", len(unmatched_ids))

print("\nSample unmatched IDs:")
print(sorted(unmatched_ids)[:10])

print("\nCheck whether unmatched IDs exist in source payroll data:")

source_ids = set(
    source["payroll_item_id"]
    .dropna()
    .astype(str)
    .str.strip()
)

missing_from_source = unmatched_ids - source_ids

print("Unmatched IDs missing from source:", len(missing_from_source))

if missing_from_source:
    print("Examples:", sorted(missing_from_source)[:10])

# ============================================================
# STEP 7: DIAGNOSE AND MATCH PAYROLL VALIDATION IDS
# ============================================================

# Standardize payroll item IDs before matching
results_eval["payroll_item_id"] = (
    results_eval["payroll_item_id"]
    .astype("string")
    .str.strip()
)

labels_eval["payroll_item_id"] = (
    labels_eval["payroll_item_id"]
    .astype("string")
    .str.strip()
)

# Remove missing IDs from the comparison
result_ids = set(
    results_eval["payroll_item_id"].dropna()
)

validation_ids = set(
    labels_eval["payroll_item_id"].dropna()
)

# Find validation IDs absent from detection results
missing_from_results = validation_ids - result_ids

print("\n--- DETECTION RESULT ID DIAGNOSTIC ---")
print("Unique validation IDs:", len(validation_ids))
print("Unique detection result IDs:", len(result_ids))
print("Validation IDs missing from results:", len(missing_from_results))

if missing_from_results:
    print("Examples:", sorted(missing_from_results)[:20])

# ============================================================
# PAYROLL VALIDATION - INCLUDE ALL 100 VALIDATION RECORDS
# ============================================================

# Start with validation labels so that all 100 records
# remain in the evaluation, even when the detector misses them.

evaluation = labels_eval[
    ["payroll_item_id", "anomaly_type"]
].merge(
    results_eval,
    on="payroll_item_id",
    how="left",
    indicator=True,
    validate="one_to_one"
)

# Identify records that were found and not found
evaluation["detector_result_found"] = (
    evaluation["_merge"] == "both"
)

print("\n--- PAYROLL RESULT VALIDATION ---")

print("Total validation records:", len(labels_eval))

print(
    "Validation records with detection results:",
    int(evaluation["detector_result_found"].sum())
)

print(
    "Validation records without detection results:",
    int((~evaluation["detector_result_found"]).sum())
)

print(
    "Unique validation IDs evaluated:",
    evaluation["payroll_item_id"].nunique()
)

print("\nValidation anomaly types:")
print(
    evaluation["anomaly_type"].value_counts(dropna=False)
)

print("\nDetection result availability:")
print(
    evaluation["detector_result_found"].value_counts()
)

# Display validation records that have no detection result
missed_records = evaluation.loc[
    ~evaluation["detector_result_found"],
    ["payroll_item_id", "anomaly_type"]
]

print("\n--- VALIDATION RECORDS WITHOUT DETECTION RESULTS ---")
print(missed_records.head(20).to_string(index=False))

# ============================================================
# REPORT UNMATCHED VALIDATION IDS
# ============================================================

matched_ids = set(
    evaluation["payroll_item_id"].dropna()
)

unmatched_ids = validation_ids - matched_ids

print("\n--- UNMATCHED VALIDATION IDS ---")
print("Total unmatched validation IDs:", len(unmatched_ids))

if unmatched_ids:
    print("Examples:", sorted(unmatched_ids)[:20])


# STEP 8: DEBUG COLUMN NAMES

print("\n--- DEBUG COLUMN CHECK ---")

print("\ndf columns:")
print(df.columns.tolist())

print("\nvalidation columns:")
print(validation.columns.tolist())

print("\ndf shape:", df.shape)
print("validation shape:", validation.shape)

# STEP 11: VERIFY PAYROLL ID MAPPING

print("\n--- VALIDATION ID MAPPING CHECK ---")

if "labels" in globals() and "payroll_item_id" in labels.columns:

    print("\nValidation payroll item IDs:")
    print(labels["payroll_item_id"].head(10).tolist())

    print("\nSource payroll item IDs:")
    print(source["payroll_item_id"].head(10).tolist())

    # Find matching IDs
    source_ids = set(source["payroll_item_id"].astype(str).str.strip())
    validation_ids = set(labels["payroll_item_id"].astype(str).str.strip())

    matched_ids = source_ids.intersection(validation_ids)

    print("\nTotal source IDs:", len(source_ids))
    print("Total validation IDs:", len(validation_ids))
    print("Matching IDs:", len(matched_ids))
    print("Unmatched validation IDs:", len(validation_ids - source_ids))

else:
    print("Validation labels or payroll_item_id column not found.")

# --- PAYROLL VALIDATION DIAGNOSTICS ---

print("\n--- PAYROLL VALIDATION DIAGNOSTICS ---")

print("Total validation records:", len(labels_eval))
print("Total detection results:", len(results_eval))

# Standardize IDs before comparing
validation_ids = set(
    labels_eval["payroll_item_id"]
    .dropna()
    .astype(str)
    .str.strip()
)

detection_ids = set(
    results_eval["payroll_item_id"]
    .dropna()
    .astype(str)
    .str.strip()
)

# Find IDs without matching detection results
missing_detection_ids = validation_ids - detection_ids

print("Validation IDs:", len(validation_ids))
print("Detection IDs:", len(detection_ids))
print("Validation IDs without detection results:", len(missing_detection_ids))
print("Examples:", sorted(missing_detection_ids)[:20])

# ==================================================
# INVESTIGATE VALIDATION RECORDS MISSED BY DETECTOR
# ==================================================

print("\n--- INVESTIGATING MISSED PAYROLL ANOMALIES ---")

# Get validation IDs that are absent from detection results
validation_ids = set(
    labels["payroll_item_id"].astype(str).str.strip()
)

detected_ids = set(
    results_with_ids["payroll_item_id"]
    .dropna()
    .astype(str)
    .str.strip()
)

missed_ids = validation_ids - detected_ids

print("Total validation IDs:", len(validation_ids))
print("Detected validation IDs:", len(validation_ids & detected_ids))
print("Missed validation IDs:", len(missed_ids))

# Find missed records in the original payroll dataset
missed_records = source[
    source["payroll_item_id"]
    .astype(str)
    .str.strip()
    .isin(missed_ids)
].copy()

# Attach the expected anomaly labels
missed_records = missed_records.merge(
    labels[["payroll_item_id", "anomaly_type"]],
    on="payroll_item_id",
    how="left",
    validate="many_to_one"
)

print("\n--- MISSED RECORDS FROM PAYROLL DATA ---")

print("Missed payroll rows:", len(missed_records))

print(
    missed_records.head(20).to_string(index=False)
)

print("\n--- MISSED ANOMALIES BY TYPE ---")

print(
    missed_records["anomaly_type"].value_counts(dropna=False)
)

# Save the investigation results
missed_records.to_csv(
    "missed_payroll_anomalies.csv",
    index=False
)

print("\nSaved: missed_payroll_anomalies.csv")

# ==================================================
# INSPECT MISSED PAYROLL ANOMALIES
# ==================================================

import pandas as pd

missed = pd.read_csv("missed_payroll_anomalies.csv")

print("\n--- MISSED ANOMALY DETAILS ---")

columns_to_check = [
    "payroll_item_id",
    "anomaly_type",
    "gross_pay",
    "total_deductions",
    "calculated_net_pay",
    "net_pay_difference",
    "duplicate_payment",
    "negative_net",
    "overtime_hours",
    "variable_pay"
]

available_columns = [
    col for col in columns_to_check
    if col in missed.columns
]

print(missed[available_columns].head(20).to_string(index=False))

print("\n--- MISSING VALUES ---")
print(missed[available_columns].isna().sum())

print("\n--- ANOMALY COUNTS ---")
print(missed["anomaly_type"].value_counts())

# Inspect the missed payroll anomalies

import pandas as pd
from pathlib import Path

output_file = Path("missed_payroll_anomalies.csv")

if output_file.exists():
    missed = pd.read_csv(output_file)

    print("\n--- MISSED ANOMALY DETAILS ---")
    print("Total missed records:", len(missed))
    print("\nAnomaly counts:")
    print(missed["anomaly_type"].value_counts())

    print("\nFirst 20 missed records:")
    print(missed.head(20).to_string(index=False))

else:
    print("ERROR: missed_payroll_anomalies.csv was not found.")


# ==================================================
# MISSED ANOMALY SUMMARY REPORT
# ==================================================

print("\n--- MISSED ANOMALY SUMMARY REPORT ---")

# Count missed anomalies by type
anomaly_summary = missed.groupby("anomaly_type").size()

print("\n1. Missed anomalies by type:")
print(anomaly_summary.sort_values(ascending=False))

# Check missing values
print("\n2. Missing values in missed records:")
print(missed.isnull().sum().sort_values(ascending=False).head(10))

# Check whether detector flags are available
flag_columns = [
    "duplicate_payment",
    "negative_net",
    "net_pay_difference",
]

available_flags = [
    col for col in flag_columns
    if col in missed.columns
]

if available_flags:
    print("\n3. Detector-related values:")
    print(missed[available_flags].describe())

# Save summary
anomaly_summary.to_csv("missed_anomaly_summary.csv", header=["count"])

print("\nSaved: missed_anomaly_summary.csv")
print("\nMissed anomaly analysis completed.") 

# ==========================================
# INVESTIGATE MISSING VALUES
# ==========================================

print("\n--- MISSING VALUE INVESTIGATION ---")

# Check variable_pay_type by anomaly type
if "variable_pay_type" in missed.columns:
    print("\nMissing variable_pay_type by anomaly type:")

    print(
        missed.assign(
            variable_pay_type_missing=missed["variable_pay_type"].isna()
        )
        .groupby("anomaly_type")["variable_pay_type_missing"]
        .agg(["sum", "count"])
    )

# Check whether important payroll fields are missing
important_columns = [
    "gross_pay",
    "total_deductions",
    "calculated_net_pay",
    "net_pay_difference",
    "variable_pay",
    "variable_pay_type",
]

available_columns = [
    col for col in important_columns
    if col in missed.columns
]

print("\nMissing values in important payroll fields:")
print(missed[available_columns].isna().sum())

# Save investigation results
missing_report = missed[
    ["payroll_item_id", "anomaly_type"] + available_columns
].copy()

missing_report.to_csv(
    "missed_payroll_missing_values_report.csv",
    index=False
)

print("\nSaved: missed_payroll_missing_values_report.csv")
print("Missing-value investigation completed.")


# ==========================================
# CHECK DETECTOR FLAGS FOR MISSED RECORDS
# ==========================================

print("\n--- DETECTOR FLAG INVESTIGATION ---")

flag_columns = [
    "duplicate_payment",
    "negative_net",
    "net_pay_difference",
    "overtime_hours",
    "overtime_pay",
    "variable_pay",
    "gross_pay",
    "total_deductions",
    "calculated_net_pay",
]

available_flags = [
    col for col in flag_columns
    if col in missed.columns
]

print("\nAvailable fields:")
print(available_flags)

print("\nMissed records by anomaly type:")
print(
    missed.groupby("anomaly_type")[available_flags]
    .agg(["count", "mean"])
    .to_string()
)

print("\nSaved investigation report:")
missed[["payroll_item_id", "anomaly_type"] + available_flags].to_csv(
    "missed_detector_flag_report.csv",
    index=False
)

print("missed_detector_flag_report.csv")

# ==========================================
# INVESTIGATE MISSING VARIABLE PAY TYPES
# ==========================================

print("\n--- MISSING VARIABLE PAY TYPE ANALYSIS ---")

print(
    "Total missed records:",
    len(missed)
)

print(
    "\nMissing variable_pay_type by anomaly:"
)

print(
    missed.groupby("anomaly_type")["variable_pay_type"]
    .apply(lambda x: x.isna().sum())
    .to_string()
)

print(
    "\nMissing variable_pay_type percentage:"
)

print(
    round(
        missed["variable_pay_type"].isna().mean() * 100,
        2
    ),
    "%"
)

print("\n--- INVESTIGATION COMPLETED ---")

# ==========================================
# NUMERIC FIELD INVESTIGATION
# ==========================================

print("\n--- NUMERIC FIELD INVESTIGATION ---")

numeric_fields = [
    "overtime_pay",
    "variable_pay",
    "gross_pay",
    "total_deductions",
    "net_pay"
]

available_numeric_fields = [
    col for col in numeric_fields
    if col in missed.columns
]

print("\nAvailable numeric fields:")
print(available_numeric_fields)

print("\nMissing values in numeric fields:")

print(
    missed[available_numeric_fields]
    .isna()
    .sum()
    .to_string()
)

print("\nNumeric field summary:")

print(
    missed[available_numeric_fields]
    .describe()
    .round(2)
    .to_string()
)

print("\n--- NUMERIC INVESTIGATION COMPLETED ---")

# ==========================================
# INVESTIGATE MISSED ANOMALY PATTERNS
# ==========================================

print("\n--- MISSED ANOMALY PATTERN ANALYSIS ---")

# Count missed anomalies by type
print("\nMissed records by anomaly type:")
print(missed["anomaly_type"].value_counts().to_string())

# Check numeric fields by anomaly type
check_fields = [
    "overtime_pay",
    "variable_pay",
    "gross_pay",
    "total_deductions"
]

check_fields = [
    col for col in check_fields
    if col in missed.columns
]

print("\nNumeric field averages by anomaly type:")
print(
    missed.groupby("anomaly_type")[check_fields]
    .mean()
    .round(2)
    .to_string()
)

# Count records where both pay fields are zero
if {"overtime_pay", "variable_pay"}.issubset(missed.columns):
    zero_pay_records = (
        (missed["overtime_pay"] == 0)
        & (missed["variable_pay"] == 0)
    )

    print(
        "\nRecords with zero overtime and variable pay:",
        int(zero_pay_records.sum())
    )

print("\n--- PATTERN ANALYSIS COMPLETED ---")

# ============================================================
# CORTEXHR PAYROLL ANOMALY DETECTION
# FINAL DETECTION, EVALUATION AND REPORTING
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

print("\n" + "=" * 65)
print("CORTEXHR PAYROLL ANOMALY DETECTION")
print("FINAL VALIDATION AND REPORTING")
print("=" * 65)


# ============================================================
# STEP 1: VERIFY DATASET
# ============================================================

if "df" not in globals():
    raise NameError(
        "The payroll DataFrame 'df' is missing. "
        "Load the payroll dataset before running this section."
    )

if df.empty:
    raise ValueError("The payroll dataset is empty.")

# Work on a copy so the original DataFrame is preserved.
df = df.copy()

print("\nSTEP 1: DATASET INFORMATION")

print("Total payroll records:", len(df))
print("Total columns:", len(df.columns))

print("\nAvailable columns:")
print(df.columns.tolist())


# ============================================================
# STEP 2: CREATE OUTPUT FOLDER
# ============================================================

output_dir = Path("reports")
output_dir.mkdir(parents=True, exist_ok=True)


# ============================================================
# STEP 3: VERIFY PAYROLL FIELDS
# ============================================================

numeric_candidates = [
    "overtime_pay",
    "variable_pay",
    "gross_pay",
    "total_deductions",
    "net_pay"
]

available_numeric = [
    col for col in numeric_candidates
    if col in df.columns
]

if not available_numeric:
    raise ValueError(
        "No expected numerical payroll columns were found. "
        "Check the actual dataset column names."
    )

for col in available_numeric:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

print("\nSTEP 2: NUMERICAL FIELD VALIDATION")

print(
    df[available_numeric]
    .isna()
    .sum()
    .rename("missing_values")
    .to_string()
)


# ============================================================
# STEP 4: RULE-BASED ANOMALY DETECTION
# ============================================================

print("\nSTEP 3: RULE-BASED DETECTION")

rule_columns = []


# RULE 1: Duplicate payroll records

duplicate_candidates = [
    col for col in [
        "employee_id",
        "month",
        "period_start",
        "period_end"
    ]
    if col in df.columns
]

# Use only the columns available in the dataset.
# Do not mark all rows as duplicates if no identifying fields exist.
if "employee_id" in df.columns and len(
    duplicate_candidates
) >= 2:

    df["duplicate_payment"] = df.duplicated(
        subset=duplicate_candidates,
        keep=False
    )

else:
    df["duplicate_payment"] = False

rule_columns.append("duplicate_payment")


# RULE 2: Negative net pay

if "net_pay" in df.columns:

    df["negative_net_pay"] = df["net_pay"] < 0

else:
    df["negative_net_pay"] = False

rule_columns.append("negative_net_pay")


# RULE 3: Zero net pay

if "net_pay" in df.columns:

    df["zero_net_pay"] = (
        df["net_pay"].eq(0)
        & df["net_pay"].notna()
    )

else:
    df["zero_net_pay"] = False

rule_columns.append("zero_net_pay")


# RULE 4: Negative gross pay

if "gross_pay" in df.columns:

    df["negative_gross_pay"] = df["gross_pay"] < 0

else:
    df["negative_gross_pay"] = False

rule_columns.append("negative_gross_pay")


# RULE 5: Unusually high overtime

if "overtime_pay" in df.columns:

    overtime = df["overtime_pay"]

    overtime_mean = overtime.mean()
    overtime_std = overtime.std()

    if (
        pd.notna(overtime_mean)
        and pd.notna(overtime_std)
        and overtime_std > 0
    ):

        overtime_threshold = (
            overtime_mean + 3 * overtime_std
        )

        df["overtime_spike"] = (
            overtime > overtime_threshold
        )

    else:
        df["overtime_spike"] = False

else:
    df["overtime_spike"] = False

rule_columns.append("overtime_spike")


# RULE 6: Unusually high deductions

if "total_deductions" in df.columns:

    deductions = df["total_deductions"]

    deductions_mean = deductions.mean()
    deductions_std = deductions.std()

    if (
        pd.notna(deductions_mean)
        and pd.notna(deductions_std)
        and deductions_std > 0
    ):

        deductions_threshold = (
            deductions_mean + 3 * deductions_std
        )

        df["high_deductions"] = (
            deductions > deductions_threshold
        )

    else:
        df["high_deductions"] = False

else:
    df["high_deductions"] = False

rule_columns.append("high_deductions")


# RULE 7: Negative total deductions

if "total_deductions" in df.columns:

    df["negative_deductions"] = (
        df["total_deductions"] < 0
    )

else:
    df["negative_deductions"] = False

rule_columns.append("negative_deductions")


# RULE 8: Missing critical payroll values

critical_columns = [
    col for col in [
        "gross_pay",
        "total_deductions",
        "net_pay"
    ]
    if col in df.columns
]

if critical_columns:

    df["missing_critical_payroll"] = (
        df[critical_columns].isna().any(axis=1)
    )

else:
    df["missing_critical_payroll"] = False

rule_columns.append("missing_critical_payroll")


# Combine all rules.

df["rule_based_anomaly"] = (
    df[rule_columns]
    .fillna(False)
    .any(axis=1)
)

print("\nRule-based detection counts:")

for rule in rule_columns:

    print(
        f"{rule}: "
        f"{int(df[rule].fillna(False).sum())}"
    )

print(
    "\nRecords flagged by at least one rule:",
    int(df["rule_based_anomaly"].sum())
)


# ============================================================
# STEP 5: ISOLATION FOREST
# ============================================================

print("\nSTEP 4: ISOLATION FOREST")

# Use only numerical payroll features.
# Exclude labels, identifiers, and existing prediction flags.

excluded_columns = {
    "employee_id",
    "run_id",
    "payroll_item_id",
    "anomaly_type",
    "is_anomaly",
    "anomaly_label",
    "rule_based_anomaly",
    "isolation_forest_anomaly",
    "combined_anomaly"
}

feature_columns = [
    col for col in available_numeric
    if col not in excluded_columns
]

if not feature_columns:
    raise ValueError(
        "No suitable numerical features are available "
        "for Isolation Forest."
    )

# Remove rows that have no usable numerical features.
valid_feature_rows = (
    df[feature_columns]
    .notna()
    .any(axis=1)
)

X = df.loc[
    valid_feature_rows,
    feature_columns
].copy()

if len(X) < 2:
    raise ValueError(
        "At least two usable records are required "
        "for Isolation Forest."
    )

# Fit the imputer and model on the available payroll data.
# contamination=0.05 means approximately 5% are expected
# to be flagged as unusual; it is a modelling assumption,
# not a measured error rate.

model = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "isolation_forest",
        IsolationForest(
            n_estimators=200,
            contamination=0.05,
            random_state=42
        )
    )
])

model.fit(X)

predictions = model.predict(X)

df["isolation_forest_anomaly"] = False

df.loc[
    valid_feature_rows,
    "isolation_forest_anomaly"
] = predictions == -1

print(
    "Numerical features used:",
    feature_columns
)

print(
    "Records evaluated by Isolation Forest:",
    len(X)
)

print(
    "Isolation Forest anomalies:",
    int(df["isolation_forest_anomaly"].sum())
)


# ============================================================
# STEP 6: COMBINE BOTH DETECTORS
# ============================================================

print("\nSTEP 5: COMBINED DETECTOR")

df["combined_anomaly"] = (
    df["rule_based_anomaly"]
    | df["isolation_forest_anomaly"]
)

print(
    "Rule-based anomalies:",
    int(df["rule_based_anomaly"].sum())
)

print(
    "Isolation Forest anomalies:",
    int(df["isolation_forest_anomaly"].sum())
)

print(
    "Combined suspicious records:",
    int(df["combined_anomaly"].sum())
)

# A record flagged by both methods is still one record.
print(
    "Records flagged by both methods:",
    int(
        (
            df["rule_based_anomaly"]
            & df["isolation_forest_anomaly"]
        ).sum()
    )
)


# ============================================================
# STEP 7: SAVE DETECTION RESULTS
# ============================================================

print("\nSTEP 6: SAVE REPORTS")

# Save the complete dataset with detector flags.

all_results_path = (
    output_dir / "payroll_all_detection_results.csv"
)

df.to_csv(
    all_results_path,
    index=False
)

# Save records flagged by at least one detector.

suspicious_records = df.loc[
    df["combined_anomaly"]
].copy()

suspicious_path = (
    output_dir / "payroll_suspicious_records.csv"
)

suspicious_records.to_csv(
    suspicious_path,
    index=False
)

# Save rule counts.

rule_summary = pd.DataFrame({
    "rule_name": rule_columns,
    "flagged_records": [
        int(df[rule].fillna(False).sum())
        for rule in rule_columns
    ]
})

rule_summary_path = (
    output_dir / "payroll_rule_summary.csv"
)

rule_summary.to_csv(
    rule_summary_path,
    index=False
)

print("Saved:", all_results_path.resolve())
print("Saved:", suspicious_path.resolve())
print("Saved:", rule_summary_path.resolve())


# ============================================================
# STEP 8: EVALUATE AGAINST VERIFIED LABELS IF AVAILABLE
# ============================================================

print("\nSTEP 7: MODEL EVALUATION")

# Metrics are calculated only when the current DataFrame
# contains an actual, verified binary ground-truth label.
#
# Do not treat the detector's own predictions as true labels.
# Do not treat a file of missed records alone as the full
# ground-truth dataset.

label_candidates = [
    "is_anomaly",
    "anomaly_label",
    "ground_truth",
    "actual_anomaly"
]

label_column = next(
    (
        col for col in label_candidates
        if col in df.columns
    ),
    None
)

if label_column is not None:

    labels = df[label_column]

    # Accept only explicit binary values.
    if labels.dropna().isin([0, 1, True, False]).all():

        evaluation_mask = labels.notna()

        y_true = (
            labels.loc[evaluation_mask]
            .astype(int)
        )

        y_pred = (
            df.loc[
                evaluation_mask,
                "combined_anomaly"
            ]
            .astype(int)
        )

        if y_true.nunique() == 2:

            print("Ground-truth column:", label_column)

            print(
                "Accuracy:",
                round(
                    accuracy_score(y_true, y_pred),
                    4
                )
            )

            print(
                "Precision:",
                round(
                    precision_score(
                        y_true,
                        y_pred,
                        zero_division=0
                    ),
                    4
                )
            )

            print(
                "Recall:",
                round(
                    recall_score(
                        y_true,
                        y_pred,
                        zero_division=0
                    ),
                    4
                )
            )

            print(
                "F1-score:",
                round(
                    f1_score(
                        y_true,
                        y_pred,
                        zero_division=0
                    ),
                    4
                )
            )

            print("\nConfusion matrix:")
            print(
                confusion_matrix(
                    y_true,
                    y_pred,
                    labels=[0, 1]
                )
            )

            print("\nClassification report:")
            print(
                classification_report(
                    y_true,
                    y_pred,
                    zero_division=0
                )
            )

            evaluation_status = (
                "Evaluation completed using verified binary labels."
            )

        else:

            evaluation_status = (
                "Evaluation skipped: both normal and anomalous "
                "ground-truth classes are required."
            )

    else:

        evaluation_status = (
            "Evaluation skipped: the label column is not "
            "encoded entirely as binary 0/1 values."
        )

else:

    evaluation_status = (
        "Precision, recall and F1-score were not calculated "
        "because no recognized ground-truth label column "
        "was found in the current DataFrame."
    )

print("\n", evaluation_status)


# ============================================================
# STEP 9: SAVE FINAL SUMMARY
# ============================================================

summary = pd.DataFrame([
    {
        "metric": "total_payroll_records",
        "value": len(df)
    },
    {
        "metric": "rule_based_anomalies",
        "value": int(df["rule_based_anomaly"].sum())
    },
    {
        "metric": "isolation_forest_anomalies",
        "value": int(
            df["isolation_forest_anomaly"].sum()
        )
    },
    {
        "metric": "combined_suspicious_records",
        "value": int(df["combined_anomaly"].sum())
    },
    {
        "metric": "records_flagged_by_both_methods",
        "value": int(
            (
                df["rule_based_anomaly"]
                & df["isolation_forest_anomaly"]
            ).sum()
        )
    }
])

summary_path = (
    output_dir / "payroll_final_summary.csv"
)

summary.to_csv(
    summary_path,
    index=False
)

print("\nSaved:", summary_path.resolve())


# ============================================================
# STEP 10: FINAL STATUS
# ============================================================

print("\n" + "=" * 65)
print("PAYROLL ANOMALY DETECTION FINISHED")
print("=" * 65)

print("Total records:", len(df))

print(
    "Suspicious records:",
    int(df["combined_anomaly"].sum())
)

print(
    "Normal records according to the combined detector:",
    int((~df["combined_anomaly"]).sum())
)

print("\nReports created inside the reports folder:")
print("1. payroll_all_detection_results.csv")
print("2. payroll_suspicious_records.csv")
print("3. payroll_rule_summary.csv")
print("4. payroll_final_summary.csv")

print("\nFinal detection pipeline completed.")