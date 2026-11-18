import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# =====================================
# TASK 16 - HISTORICAL HEADCOUNT ANALYSIS
# =====================================

print("\n===== TASK 16: HEADCOUNT ANALYSIS =====")

# Locate dataset
files = list(Path(".").rglob("monthly_headcount_history.csv"))

if not files:
    raise FileNotFoundError("Monthly headcount dataset not found!")

file_path = files[0]

# Load dataset
df = pd.read_csv(file_path)

# Select total company records
df = df[df["department_id"] == "ALL"].copy()

# Convert columns
df["month"] = pd.to_datetime(df["month"])
df["headcount_end"] = pd.to_numeric(
    df["headcount_end"], errors="coerce"
)

# Sort historical records
df = df.sort_values("month")

# Remove missing values
df = df.dropna(subset=["month", "headcount_end"])

# Check duplicates
print("\nDuplicate months:", df["month"].duplicated().sum())

# Historical summary
print("\n===== HISTORICAL SUMMARY =====")

print("Total months:", len(df))
print("Starting headcount:", df.iloc[0]["headcount_end"])
print("Latest headcount:", df.iloc[-1]["headcount_end"])

print(
    "Overall headcount growth:",
    round(
        df.iloc[-1]["headcount_end"]
        - df.iloc[0]["headcount_end"],
        2
    )
)

# =====================================
# VISUALIZATION
# =====================================

plt.figure(figsize=(14, 6))

plt.plot(
    df["month"],
    df["headcount_end"],
    marker="o",
    label="Monthly Headcount"
)

plt.title("CortexHR - Historical Monthly Headcount")

plt.xlabel("Month")
plt.ylabel("Number of Employees")

plt.grid(True)
plt.legend()
plt.xticks(rotation=45)

plt.tight_layout()

# Create output folder
output_dir = Path("outputs/task16")
output_dir.mkdir(parents=True, exist_ok=True)

# Save chart
chart_path = output_dir / "historical_headcount.png"

plt.savefig(chart_path, dpi=300)

print("\nChart saved:", chart_path)

plt.show()

print("completed")


# =====================================
# STEP 4 - SEASONALITY ANALYSIS
# =====================================

print("\n===== SEASONALITY ANALYSIS =====")

# Calculate monthly net workforce change
df["net_change"] = (
    pd.to_numeric(df["hires"], errors="coerce")
    - pd.to_numeric(df["exits"], errors="coerce")
)

df["calendar_month"] = df["month"].dt.month

# Average net change for each calendar month
seasonality = (
    df.groupby("calendar_month")["net_change"]
    .mean()
)

print("\nAverage Net Workforce Change by Month:")
print(seasonality.round(2))

# Plot seasonality
plt.figure(figsize=(12, 5))

seasonality.plot(kind="bar")

plt.title("Average Monthly Workforce Change")
plt.xlabel("Calendar Month")
plt.ylabel("Average Net Change")

plt.grid(axis="y")
plt.tight_layout()

plt.savefig(
    output_dir / "monthly_seasonality.png",
    dpi=300
)

plt.show()

# =====================================
# UNUSUAL MONTHS
# =====================================

print("\n===== UNUSUAL MONTHS =====")

print(
    df.sort_values("net_change")
    [["month", "hires", "exits", "net_change"]]
    .head(10)
)

# =====================================
# WORKFORCE EVENTS
# =====================================

print("\n===== WORKFORCE EVENTS =====")

event_files = list(
    Path(".").rglob("workforce_events.csv")
)

events = pd.read_csv(event_files[0])

print(events.to_string(index=False))

print("\n===== STEP 4 COMPLETED =====")