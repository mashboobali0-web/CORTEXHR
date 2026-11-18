import pandas as pd
import numpy as np
from pathlib import Path

print("\n===== TASK 16: SEASONAL BASELINE =====")

# Locate dataset
files = list(
    Path(".").rglob("monthly_headcount_history.csv")
)

if not files:
    raise FileNotFoundError("Dataset not found")

df = pd.read_csv(files[0])

# Select company-level records
df = df[df["department_id"] == "ALL"].copy()

df["month"] = pd.to_datetime(df["month"])

df = df.sort_values("month")

# Prepare monthly time series
df = df.set_index("month")

df = df[["headcount_end", "exits"]].apply(
    pd.to_numeric, errors="coerce"
)

df = df.asfreq("MS")

df = df.dropna()

# Baseline forecasting function
def seasonal_baseline(train, target_dates, column):

    values = train[column]

    # Average year-over-year change
    yearly_changes = (
        values - values.shift(12)
    ).dropna()

    trend = yearly_changes.tail(12).mean()

    predictions = []

    for date in target_dates:

        previous_year = date - pd.DateOffset(months=12)

        seasonal_value = values.loc[previous_year]

        prediction = seasonal_value + trend

        predictions.append(max(0, prediction))

    return predictions


# =====================================
# BACKTESTING
# =====================================

print("\n===== SIX MONTH BACKTEST =====")

train = df.iloc[:-6].copy()

test = df.iloc[-6:].copy()

backtest_results = []

for column in ["headcount_end", "exits"]:

    predictions = seasonal_baseline(
        train,
        test.index,
        column
    )

    for date, actual, predicted in zip(
        test.index,
        test[column],
        predictions
    ):

        backtest_results.append({
            "month": date,
            "metric": column,
            "actual": actual,
            "predicted": predicted,
            "error": actual - predicted
        })


backtest = pd.DataFrame(backtest_results)

print(backtest.to_string(index=False))


# =====================================
# ERROR METRICS
# =====================================

print("\n===== BASELINE ERROR METRICS =====")

for metric in ["headcount_end", "exits"]:

    result = backtest[
        backtest["metric"] == metric
    ]

    mae = np.mean(
        np.abs(result["error"])
    )

    rmse = np.sqrt(
        np.mean(result["error"] ** 2)
    )

    print(f"\nMetric: {metric}")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")


# Save backtest
output_dir = Path("outputs/task16")

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

backtest.to_csv(
    output_dir / "baseline_backtest.csv",
    index=False
)


# =====================================
# SIX MONTH FUTURE FORECAST
# =====================================

print("\n===== SIX MONTH FORECAST =====")

future_dates = pd.date_range(
    start=df.index[-1] + pd.offsets.MonthBegin(1),
    periods=6,
    freq="MS"
)

forecast_results = []

for column in ["headcount_end", "exits"]:

    predictions = seasonal_baseline(
        df,
        future_dates,
        column
    )

    for date, prediction in zip(
        future_dates,
        predictions
    ):

        forecast_results.append({
            "forecast_month": date,
            "metric": column,
            "forecast_value": round(prediction, 2)
        })


forecast = pd.DataFrame(forecast_results)

print(forecast.to_string(index=False))

forecast.to_csv(
    output_dir / "baseline_forecast.csv",
    index=False
)

print("\nBacktest saved successfully.")
print("Baseline forecast saved successfully.")

print("\n===== BASELINE COMPLETED =====")