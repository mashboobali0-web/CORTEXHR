from pathlib import Path
import joblib
import numpy as np

from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel, Field
from app.chatbot_service import (
    chat,
    get_session,
    save_conversation
)

app = FastAPI(title="CortexHR API", version="1.0.0")

# Project directories
BASE_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = BASE_DIR / "models"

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


@app.get("/v1/health")
def health():
    return {"status": "ok", "service": "cortexhr"}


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
