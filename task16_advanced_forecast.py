import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error

print("\n===== TASK 16: ADVANCED SARIMAX FORECAST =====")

# =====================================
# 1. LOAD DATA
# =====================================

data_file = list(
    Path(".").rglob("monthly_headcount_history.csv")
)[0]

event_file = list(
    Path(".").rglob("workforce_events.csv")
)[0]

df = pd.read_csv(data_file)
events = pd.read_csv(event_file)

df = df[df["department_id"] == "ALL"].copy()

df["month"] = pd.to_datetime(df["month"])

df = df.sort_values("month").set_index("month")

for col in ["headcount_end", "exits"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df[["headcount_end", "exits"]].asfreq("MS")

df = df.dropna()

# =====================================
# 2. CREATE EVENT FEATURES
# =====================================

events["start_date"] = pd.to_datetime(events["start_date"])
events["end_date"] = pd.to_datetime(events["end_date"])

def create_event_features(dates):

    features = pd.DataFrame(index=dates)

    features["active_events"] = 0
    features["hiring_freeze"] = 0
    features["hiring_drive"] = 0
    features["scale_up"] = 0

    for _, event in events.iterrows():

        active = (
            (dates >= event["start_date"]) &
            (dates <= event["end_date"])
        )

        name = str(event["event_name"]).lower()

        features.loc[active, "active_events"] += 1

        if "freeze" in name:
            features.loc[active, "hiring_freeze"] = 1

        if "hiring drive" in name:
            features.loc[active, "hiring_drive"] = 1

        if "scale-up" in name or "scale up" in name:
            features.loc[active, "scale_up"] = 1

    return features


X = create_event_features(df.index)

# =====================================
# 3. SARIMAX FUNCTION
# =====================================

def train_sarimax(train, train_exog, future_exog):

    model = SARIMAX(
        train,
        exog=train_exog,
        order=(1, 1, 1),
        seasonal_order=(1, 0, 0, 12),
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    fitted = model.fit(disp=False, maxiter=200)

    forecast = fitted.get_forecast(
        steps=len(future_exog),
        exog=future_exog
    )

    return fitted, forecast


# =====================================
# 4. BACKTESTING
# =====================================

print("\n===== SIX MONTH BACKTEST =====")

train = df.iloc[:-6]
test = df.iloc[-6:]

X_train = X.iloc[:-6]
X_test = X.iloc[-6:]

backtest_results = []

for metric in ["headcount_end", "exits"]:

    fitted, forecast = train_sarimax(
        train[metric],
        X_train,
        X_test
    )

    predictions = forecast.predicted_mean

    for date, actual, predicted in zip(
        test.index,
        test[metric],
        predictions
    ):

        backtest_results.append({
            "month": date,
            "metric": metric,
            "actual": actual,
            "predicted": max(0, predicted),
            "error": actual - max(0, predicted)
        })


backtest = pd.DataFrame(backtest_results)

print(backtest.to_string(index=False))

# =====================================
# 5. EVALUATION
# =====================================

print("\n===== SARIMAX PERFORMANCE =====")

for metric in ["headcount_end", "exits"]:

    result = backtest[
        backtest["metric"] == metric
    ]

    mae = mean_absolute_error(
        result["actual"],
        result["predicted"]
    )

    rmse = np.sqrt(
        mean_squared_error(
            result["actual"],
            result["predicted"]
        )
    )

    print(f"\nMetric: {metric}")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")


# =====================================
# 6. SIX MONTH FUTURE FORECAST
# =====================================

future_dates = pd.date_range(
    start=df.index[-1] + pd.offsets.MonthBegin(1),
    periods=6,
    freq="MS"
)

# Assumption: no future workforce events
# are currently scheduled in the dataset.

future_X = create_event_features(future_dates)

forecast_results = []

print("\n===== SIX MONTH FUTURE FORECAST =====")

for metric in ["headcount_end", "exits"]:

    fitted, forecast = train_sarimax(
        df[metric],
        X,
        future_X
    )

    predicted = forecast.predicted_mean

    intervals = forecast.conf_int(alpha=0.20)

    for i, date in enumerate(future_dates):

        forecast_results.append({
            "forecast_month": date,
            "metric": metric,
            "forecast_value": round(
                max(0, predicted.iloc[i]), 2
            ),
            "lower_80": round(
                max(0, intervals.iloc[i, 0]), 2
            ),
            "upper_80": round(
                max(0, intervals.iloc[i, 1]), 2
            )
        })


forecast_df = pd.DataFrame(forecast_results)

print(forecast_df.to_string(index=False))


# =====================================
# 7. SAVE RESULTS
# =====================================

output_dir = Path("outputs/task16")

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

backtest.to_csv(
    output_dir / "sarimax_backtest.csv",
    index=False
)

forecast_df.to_csv(
    output_dir / "sarimax_forecast.csv",
    index=False
)

print("\nBacktest saved successfully.")
print("Forecast saved successfully.")

print("\n===== SARIMAX COMPLETED =====")

# =====================================
# STEP 7 - FORECAST VISUALIZATION
# =====================================

print("\n===== FORECAST VISUALIZATION =====")

# Select headcount forecast
headcount_forecast = forecast_df[
    forecast_df["metric"] == "headcount_end"
].copy()

# Historical data
historical = df["headcount_end"]

# Plot
plt.figure(figsize=(14, 7))

plt.plot(
    historical.index,
    historical.values,
    label="Historical Headcount",
    marker="o"
)

plt.plot(
    headcount_forecast["forecast_month"],
    headcount_forecast["forecast_value"],
    label="SARIMAX Forecast",
    marker="o",
    linestyle="--"
)

# 80% prediction interval
plt.fill_between(
    headcount_forecast["forecast_month"],
    headcount_forecast["lower_80"],
    headcount_forecast["upper_80"],
    alpha=0.25,
    label="80% Prediction Interval"
)

plt.title(
    "CortexHR - Six Month Headcount Forecast"
)

plt.xlabel("Month")
plt.ylabel("Employee Headcount")

plt.legend()
plt.grid(True)

plt.xticks(rotation=45)

plt.tight_layout()

# Save chart
chart_path = (
    output_dir / "sarimax_forecast_chart.png"
)

plt.savefig(chart_path, dpi=300)

plt.show()

print("Forecast chart saved:", chart_path)

print("\n===== STEP 7 COMPLETED =====")



print("\n===== FORECAST VALIDATION =====")

print("Latest historical headcount:")
print(df["headcount_end"].iloc[-1])

print("\nForecast headcount:")
print(
    forecast_df[
        forecast_df["metric"] == "headcount_end"
    ][
        ["forecast_month", "forecast_value",
         "lower_80", "upper_80"]
    ].to_string(index=False)
)

print("\n===== VALIDATION COMPLETED =====")

# =====================================
# STEP 9 - FINAL SAMPLE FORMAT
# =====================================

print("\n===== FINAL FORECAST EXPORT =====")

# Read sample structure
sample_file = list(
    Path(".").rglob("sample_forecast.csv")
)[0]

sample = pd.read_csv(sample_file)

# Prepare final output
final_forecast = forecast_df.copy()

final_forecast.insert(
    0,
    "forecast_id",
    [
        f"FC-{i:04d}"
        for i in range(1, len(final_forecast) + 1)
    ]
)

final_forecast["department_id"] = "ALL"

final_forecast["method"] = (
    "SARIMAX(1,1,1)x(1,0,0,12) with event indicators"
)

final_forecast["trained_through"] = (
    df.index.max().strftime("%Y-%m")
)

final_forecast["model_version"] = "sarimax-event-v1"

# Match exact sample column order
final_forecast = final_forecast[
    sample.columns
]

# Save final forecast
final_path = (
    output_dir / "task16_final_forecast.csv"
)

final_forecast.to_csv(
    final_path,
    index=False
)

# Verify
print("\nFINAL FORECAST COLUMNS:")
print(final_forecast.columns.tolist())

print("\nFINAL FORECAST:")
print(final_forecast.to_string(index=False))

print("\nSample columns match:",
      list(final_forecast.columns) == list(sample.columns))

print("\nTotal forecast records:",
      len(final_forecast))

print("\nSaved:", final_path)

print("\n===== TASK 16 FINAL EXPORT COMPLETED =====")