from pathlib import Path
import joblib
import numpy as np
import json
import pandas as pd
from typing import Any
from app.resume_service import rank_resumes

from fastapi import FastAPI, HTTPException, Header
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from app.chatbot_service import (
    chat,
    get_session,
    save_conversation
)

app = FastAPI(title="CortexHR API", version="1.0.0")

@app.get("/")
def home():
    return FileResponse(
        Path(__file__).resolve().parent.parent / "static" / "index.html"
    )

# Project directories
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

# TASK 18 - FAIRNESS AND DRIFT MONITORING

PROJECT_DIR = Path(__file__).resolve().parents[2]

MONITORING_SUMMARY_PATH = (
    PROJECT_DIR
    / "reports"
    / "task18_monitoring_summary.json"
)

# TASK 16 - WORKFORCE FORECAST
FORECAST_PATH = (
    Path(__file__).resolve().parents[4]
    / "outputs"
    / "task16"
    / "task16_final_forecast.csv"
)

forecast_data = pd.read_csv(FORECAST_PATH)

forecast_data["forecast_month"] = (
    forecast_data["forecast_month"].astype(str)
)

print("Workforce forecast data loaded successfully.")
print("Forecast records:", len(forecast_data))

# Load saved models
attendance_path = MODELS_DIR / "attendance_pipeline.joblib"
payroll_path = MODELS_DIR / "payroll_isolation_forest.joblib"

attendance_data = joblib.load(attendance_path)
payroll_data = joblib.load(payroll_path)

attendance_model = attendance_data["pipeline"]
attendance_features = attendance_data["feature_names"]

payroll_model = payroll_data["model"]
payroll_features = payroll_data["features"]
payroll_medians = payroll_data["medians"]

# Load Attrition V2 model
attrition_path = MODELS_DIR / "attrition-v2-calibrated.joblib"

attrition_model = joblib.load(attrition_path)

# Load attrition feature names
with open(
    MODELS_DIR / "attrition_v2_features.json",
    "r"
) as f:
    attrition_features = json.load(f)

# Load model metadata
with open(
    MODELS_DIR / "attrition_v2_metadata.json",
    "r"
) as f:
    attrition_metadata = json.load(f)

attrition_version = attrition_metadata["model_version"]

# PAY-BAND MODEL - TASK 15

payband_path = MODELS_DIR / "pay_band_model.joblib"

payband_data = joblib.load(payband_path)

payband_model = payband_data["model"]
payband_features = payband_data["features"]
payband_version = payband_data["model_version"]


# Input schemas
class AttendanceIn(BaseModel):
    employee_id: str
    scheduled_days: int
    present_days: int
    wfh_days: int = 0
    paid_leave_days: int = 0
    unpaid_absence_days: int = 0
    late_arrivals: int = 0
    attendance_rate: float = 0


class PayrollIn(BaseModel):
    employee_id: str
    gross_pay: float = Field(ge=0)
    total_deductions: float = Field(ge=0)
    net_pay: float

class AttritionIn(BaseModel):
    employee_id: str
    features: dict[str, Any]

class PayBandIn(BaseModel):
    role_id: str
    job_level: str
    prior_experience_years: float = Field(ge=0)
    work_location: str
    highest_education: str
    skills_count: int = Field(ge=0)
    market_index: float

class AnomalyOut(BaseModel):
    employee_id: str
    anomaly_score: float
    flagged: bool
    reason_code: str
    reason_text: str
    money_at_risk: float | None = None
    model_version: str

class ChatbotIn(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    session_id: str = "default"


class ChatbotOut(BaseModel):
    intent: str | None
    confidence: float
    reply: str
    fallback: bool

class ResumeRankIn(BaseModel):
    job_id: str
    top_k: int = Field(default=5, ge=1, le=50)


@app.get("/v1/health")
def health():
    return {"status": "ok", "service": "cortexhr"}

# =====================================
# TASK 18 - MONITORING API
# =====================================

@app.get("/v1/monitoring")
def get_monitoring_status():

    if not MONITORING_SUMMARY_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Monitoring report not found"
        )

    try:
        with open(
            MONITORING_SUMMARY_PATH,
            "r",
            encoding="utf-8"
        ) as f:
            monitoring_data = json.load(f)

        return {
            "service": "CortexHR",
            "monitoring_status": "available",
            "report": monitoring_data
        }

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail="Invalid monitoring JSON file"
        )


@app.post("/v1/anomaly/attendance", response_model=AnomalyOut)
def anomaly_attendance(row: AttendanceIn):

    data = row.model_dump()

    values = [
        data.get(feature, 0)
        for feature in attendance_features
    ]

    prediction = attendance_model.predict([values])[0]
    score = attendance_model.decision_function([values])[0]

    flagged = prediction == -1

    return {
        "employee_id": row.employee_id,
        "anomaly_score": float(score),
        "flagged": bool(flagged),
        "reason_code": "UNUSUAL_ATTENDANCE" if flagged else "NORMAL",
        "reason_text": (
            "Unusual attendance pattern detected."
            if flagged else "No unusual attendance detected."
        ),
        "money_at_risk": None,
        "model_version": "iforest-attendance-0.1"
    }


@app.post("/v1/anomaly/payroll", response_model=AnomalyOut)
def anomaly_payroll(row: PayrollIn):

    gross = row.gross_pay

    deduction_ratio = (
        row.total_deductions / gross if gross > 0 else 0
    )

    net_ratio = (
        row.net_pay / gross if gross > 0 else 0
    )

    calculated_net = gross - row.total_deductions

    net_difference = row.net_pay - calculated_net

    data = {
        "deduction_ratio": deduction_ratio,
        "net_ratio": net_ratio,
        "net_pay_difference": net_difference
    }

    values = [
        data[feature]
        for feature in payroll_features
    ]

    prediction = payroll_model.predict([values])[0]
    score = payroll_model.decision_function([values])[0]

    flagged = prediction == -1

    return {
        "employee_id": row.employee_id,
        "anomaly_score": float(score),
        "flagged": bool(flagged),
        "reason_code": "PAYROLL_ANOMALY" if flagged else "NORMAL",
        "reason_text": (
            "Unusual payroll values detected."
            if flagged else "No unusual payroll values detected."
        ),
        "money_at_risk": abs(float(net_difference)) if flagged else 0,
        "model_version": "payroll-anomaly-v1"
    }
# ATTRITION API - TASK 17

@app.post("/v1/attrition/predict")
def predict_attrition(row: AttritionIn):

    # Validate employee ID
    if not row.employee_id.strip():
        raise HTTPException(
            status_code=422,
            detail="Employee ID cannot be empty"
        )

    # Check missing features
    missing = [
        feature
        for feature in attrition_features
        if feature not in row.features
    ]

    if missing:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Missing required features",
                "missing_features": missing
            }
        )

    # Prepare input in correct feature order
    data = pd.DataFrame(
        [
            {
                feature: row.features[feature]
                for feature in attrition_features
            }
        ],
        columns=attrition_features
    )

    # Convert categorical job levels into numeric values
    job_level_map = {
    "L1": 1,
    "L2": 2,
    "L3": 3,
    "L4": 4,
    "L5": 5
    }

    if "job_level" in data.columns:
        data["job_level"] = data["job_level"].replace(job_level_map)

    try:
        data["job_level"] = pd.to_numeric(
            data["job_level"], errors="raise"
        )
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=422,
            detail="Invalid job_level. Use L1 to L5 or a numeric value."
        )


    # Predict attrition
    prediction = int(attrition_model.predict(data)[0])

    # Calculate attrition probability
    probabilities = attrition_model.predict_proba(data)[0]

    class_index = list(attrition_model.classes_).index(1)

    attrition_probability = float(
        probabilities[class_index]
    )

    # Return API response
    return {
        "employee_id": row.employee_id,
        "predicted_attrition": bool(prediction),
        "attrition_probability": attrition_probability,
        "model_version": attrition_version
    }

# CHATBOT API - TASK 9

# CHATBOT API - TASK 10: CONVERSATION MEMORY

@app.post("/v1/chatbot/chat", response_model=ChatbotOut)
def chatbot_endpoint(row: ChatbotIn):

    # Get conversation session
    session = get_session(row.session_id)

    message = row.message.lower().strip()

    # Check conversation memory questions
    if any(word in message for word in [
        "what did i ask you before",
        "what did i say before",
        "previous message",
        "remember my last message"
    ]):

        history = session["history"]

        if history:
            previous_message = history[-1]["user"]

            result = {
                "intent": "conversation_memory",
                "confidence": 1.0,
                "reply": f"Your previous message was: {previous_message}",
                "fallback": False
            }
        else:
            result = {
                "intent": "conversation_memory",
                "confidence": 1.0,
                "reply": "There is no previous conversation.",
                "fallback": False
            }

    else:
        # Normal chatbot response
        result = chat(row.message)

    # Save conversation
    save_conversation(
        row.session_id,
        row.message,
        result["reply"]
    )

    # Remember last intent
    session["last_intent"] = result.get("intent")

    return result

# =====================================
# PAY-BAND PREDICTION API - TASK 17
# =====================================

@app.post("/v1/payband/predict")
def predict_payband(row: PayBandIn):

    # Prepare input using the saved model's feature order
    data = pd.DataFrame(
        [{
            "role_id": row.role_id,
            "job_level": row.job_level,
            "prior_experience_years": row.prior_experience_years,
            "work_location": row.work_location,
            "highest_education": row.highest_education,
            "skills_count": row.skills_count,
            "market_index": row.market_index
        }],
        columns=payband_features
    )

    # Predict salary
    prediction = float(payband_model.predict(data)[0])

    return {
        "predicted_salary": prediction,
        "model_name": payband_data["model_name"],
        "model_version": payband_version
    }

# =====================================
# RESUME RANKING API - TASK 17
# =====================================

@app.post("/v1/resume/rank")
def resume_ranking_endpoint(row: ResumeRankIn):

    if not row.job_id.strip():
        raise HTTPException(
            status_code=422,
            detail="Job ID cannot be empty"
        )

    try:
        results = rank_resumes(
            row.job_id,
            row.top_k
        )

        return {
            "job_id": row.job_id,
            "total_results": len(results),
            "rankings": results
        }

    except ValueError as e:
        raise HTTPException(
            status_code=404,
            detail=str(e)
        )

# =====================================
# WORKFORCE FORECAST API - TASK 17
# =====================================

@app.get("/v1/forecast/predict")
def predict_workforce_forecast(
    department_id: str = "ALL",
    metric: str = "headcount_end"
):
    filtered = forecast_data[
        (forecast_data["department_id"] == department_id) &
        (forecast_data["metric"] == metric)
    ]

    if filtered.empty:
        raise HTTPException(
            status_code=404,
            detail="No forecast data found"
        )

    records = filtered.to_dict(orient="records")

    return {
        "department_id": department_id,
        "metric": metric,
        "model_version": "sarimax-event-v1",
        "forecast_count": len(records),
        "forecasts": records
    }