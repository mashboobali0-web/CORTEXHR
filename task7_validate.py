from pathlib import Path
import pandas as pd

# Locate the Task 7 output file
files = list(Path(".").rglob("task7_explained_results.csv"))

if not files:
    raise FileNotFoundError(
        "task7_explained_results.csv was not found."
    )

file_path = files[0]
df = pd.read_csv(file_path)

print("=" * 50)
print("TASK 7 VALIDATION REPORT")
print("=" * 50)

# 1. Check the dataset size
print("\n1. DATASET SIZE")
print("Rows:", len(df))
print("Columns:", len(df.columns))

# 2. Check duplicate records
print("\n2. DUPLICATE CHECK")
print("Duplicate rows:", df.duplicated().sum())

# 3. Check missing values
print("\n3. MISSING VALUES")
print(df.isnull().sum()[df.isnull().sum() > 0])

# 4. Check flagged records
print("\n4. FLAG COUNTS")
if "flagged" in df.columns:
    print(df["flagged"].value_counts(dropna=False))
else:
    print("ERROR: flagged column is missing.")

# 5. Check reason codes
print("\n5. REASON CODE COUNTS")
if "reason_code" in df.columns:
    print(df["reason_code"].value_counts(dropna=False))
else:
    print("ERROR: reason_code column is missing.")

# 6. Check financial risk values
print("\n6. MONEY AT RISK")
if "money_at_risk" in df.columns:
    money = pd.to_numeric(
        df["money_at_risk"], errors="coerce"
    )

    print("Invalid values:", money.isna().sum())
    print("Negative values:", (money < 0).sum())
    print("Minimum:", money.min())
    print("Maximum:", money.max())
    print("Total:", money.sum())

    # Check whether values are sorted from highest to lowest
    sorted_correctly = money.is_monotonic_decreasing
    print("Sorted highest to lowest:", sorted_correctly)
else:
    print("ERROR: money_at_risk column is missing.")

# 7. Check explanations
print("\n7. EXPLANATION CHECK")
if "reason_text" in df.columns:
    print(
        "Missing explanations:",
        df["reason_text"].isna().sum()
    )
    print(
        "Empty explanations:",
        df["reason_text"].astype(str).str.strip().eq("").sum()
    )
else:
    print("ERROR: reason_text column is missing.")

print("\nValidation checks completed.")
print("Remember: financial amounts need verification against")
print("the original payroll records before being accepted.")