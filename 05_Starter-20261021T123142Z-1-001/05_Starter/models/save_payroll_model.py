import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import IsolationForest

# Locate folders

MODELS_DIR = Path(__file__).resolve().parent
BASE_DIR = MODELS_DIR.parent

DATA_PATH = (
BASE_DIR
/ "mock_services"
/ "mock_data"
/ "payslips.csv"
)

# Load payroll data

if not DATA_PATH.exists():
    raise FileNotFoundError(
f"Payroll dataset not found: {DATA_PATH}"
)

df = pd.read_csv(DATA_PATH)

# Check required original columns

required_columns = [
"gross_pay",
"total_deductions",
"net_pay"
]

missing = [
col for col in required_columns
if col not in df.columns
]

if missing:
    raise ValueError(
f"Missing required columns: {missing}"
)

#Reproduce the feature calculations

df["deduction_ratio"] = np.where(
df["gross_pay"] > 0,
df["total_deductions"] / df["gross_pay"],
np.nan
)

df["net_ratio"] = np.where(
df["gross_pay"] > 0,
df["net_pay"] / df["gross_pay"],
np.nan
)

df["calculated_net_pay"] = (
df["gross_pay"] - df["total_deductions"]
)

df["net_pay_difference"] = (
df["net_pay"] - df["calculated_net_pay"]
)

#Prepare model inputs

features = [
"deduction_ratio",
"net_ratio",
"net_pay_difference"
]

X = df[features].replace(
[np.inf, -np.inf], np.nan
)

#Save preprocessing values

medians = X.median().fillna(0)
X = X.fillna(medians)

#Train Isolation Forest

model = IsolationForest(
n_estimators=100,
contamination="auto",
random_state=42
)

model.fit(X)

 #Save the model and metadata

MODEL_PATH = (
MODELS_DIR / "payroll_isolation_forest.joblib"
)

joblib.dump(
{
"model": model,
"features": features,
"medians": medians.to_dict(),
"model_version": "payroll-anomaly-v1"
},
MODEL_PATH
)

print("Payroll model saved successfully!")
print(f"Dataset rows: {len(X)}")
print(f"Features: {features}")
print(f"Saved model: {MODEL_PATH}")