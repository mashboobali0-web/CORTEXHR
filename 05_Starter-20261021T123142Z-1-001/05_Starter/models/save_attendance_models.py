from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Find the project directories
BASE_DIR = Path(__file__).resolve().parent.parent
MOCK_DATA_DIR = BASE_DIR / "mock_services" / "mock_data"
MODELS_DIR = Path(__file__).resolve().parent

# Locate the attendance dataset
possible_files = list(MOCK_DATA_DIR.glob("*attendance*.csv"))

if not possible_files:
    raise FileNotFoundError(
        f"No attendance CSV found in {MOCK_DATA_DIR}. "
        "Check your dataset location."
    )

DATA_PATH = possible_files[0]

# Load attendance data
df = pd.read_csv(DATA_PATH)

# Select numeric columns
numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()

if not numeric_columns:
    raise ValueError("No numeric attendance columns were found.")

# Exclude existing detection outputs to avoid training on previous results
excluded_columns = {
    "model_anomaly",
    "rule_based_anomaly",
    "isolation_forest_anomaly",
    "combined_anomaly",
    "flagged",
}

numeric_columns = [
    column
    for column in numeric_columns
    if column not in excluded_columns
]

if not numeric_columns:
    raise ValueError("No usable numeric input features remain.")

# Prepare the input features
X = df[numeric_columns].copy()

# Build preprocessing and detector pipeline
pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        (
            "detector",
            IsolationForest(
                contamination=0.03,
                random_state=42,
            ),
        ),
    ]
)

# Fit the pipeline
pipeline.fit(X)

# Save the fitted pipeline and its feature names
MODELS_DIR.mkdir(parents=True, exist_ok=True)

model_path = MODELS_DIR / "attendance_pipeline.joblib"

joblib.dump(
    {
        "pipeline": pipeline,
        "feature_names": numeric_columns,
        "model_version": "iforest-attendance-0.1",
    },
    model_path,
)

print("Attendance pipeline saved successfully.")
print("Dataset:", DATA_PATH)
print("Features:", numeric_columns)
print("Saved model:", model_path)
print("Training rows:", len(X))