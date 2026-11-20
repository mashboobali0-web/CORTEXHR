import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

PROJECT_DIR = BASE_DIR.parent.parent

reference_file = next(
    PROJECT_DIR.rglob("attrition_dataset.csv"),
    None
)

current_file = (
    BASE_DIR / "reports" /
    "attrition_explanations_all.csv"
)

if reference_file is None:
    print("Reference dataset not found!")
    raise SystemExit

if not current_file.exists():
    print("Current dataset not found:", current_file)
    raise SystemExit

ref = pd.read_csv(reference_file)
cur = pd.read_csv(current_file)

features = [
    "last_raise_pct",
    "attendance_rate_3m"
]

for feature in features:

    print("\n==============================")
    print("FEATURE:", feature)
    print("==============================")

    print("\nREFERENCE STATISTICS:")
    print(ref[feature].describe())

    print("\nCURRENT STATISTICS:")
    print(cur[feature].describe())

    print("\nMISSING VALUE PERCENTAGE:")

    print(
        "Reference:",
        round(ref[feature].isna().mean() * 100, 2),
        "%"
    )

    print(
        "Current:",
        round(cur[feature].isna().mean() * 100, 2),
        "%"
    )

    print("\n========== DRIFT INVESTIGATION ==========")

for feature in features:

    print(f"\nFEATURE: {feature}")

    if feature == "last_raise_pct":

        missing_change = (
            cur[feature].isna().mean()
            - ref[feature].isna().mean()
        ) * 100

        print(
            f"Missing percentage increased by "
            f"{missing_change:.2f} percentage points"
        )

        print("ACTION: Investigate missing salary raise records.")

    elif feature == "attendance_rate_3m":

        print(
            "Reference mean:",
            round(ref[feature].mean(), 4)
        )

        print(
            "Current mean:",
            round(cur[feature].mean(), 4)
        )

        print(
            "Current zero attendance:",
            (cur[feature] == 0).sum()
        )

        print(
            "Reference values above 1:",
            (ref[feature] > 1).sum()
        )

        print(
            "Current values above 1:",
            (cur[feature] > 1).sum()
        )

        print("ACTION: Investigate attendance calculation and source data.")

print("\nInvestigation completed.")

print("\n========== DATA QUALITY CHECK ==========")

print("\n1. EMPLOYEES WITH MISSING RAISE DATA")

print(
    cur.loc[
        cur["last_raise_pct"].isna(),
        ["employee_id", "last_raise_pct"]
    ].head(20).to_string(index=False)
)

print("\n2. EMPLOYEES WITH ZERO ATTENDANCE")

print(
    cur.loc[
        cur["attendance_rate_3m"] == 0,
        ["employee_id", "attendance_rate_3m"]
    ].to_string(index=False)
)

print("\n3. REFERENCE ATTENDANCE ABOVE 100%")

print(
    ref.loc[
        ref["attendance_rate_3m"] > 1,
        ["employee_id", "attendance_rate_3m"]
    ].to_string(index=False)
)