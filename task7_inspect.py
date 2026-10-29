from pathlib import Path
import pandas as pd

# Locate the official sample file
files = list(Path(".").rglob("sample_anomaly_results.csv"))

if not files:
    print("Sample file not found. Check your project folder.")
else:
    file_path = files[0]
    df = pd.read_csv(file_path)

    print("FILE:", file_path)
    print("\nTOTAL ROWS AND COLUMNS:")
    print(df.shape)

    print("\nEXACT COLUMN NAMES:")
    for column in df.columns:
        print(repr(column))

    print("\nFIRST 5 ROWS:")
    print(df.head().to_string(index=False))

    print("\nREASON CODES:")
    if "reason_code" in df.columns:
        print(df["reason_code"].value_counts(dropna=False))

    print("\nFLAG COUNTS:")
    if "flagged" in df.columns:
        print(df["flagged"].value_counts(dropna=False))