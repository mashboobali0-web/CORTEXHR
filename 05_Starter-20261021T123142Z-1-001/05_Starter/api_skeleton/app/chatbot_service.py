# ==========================================
# CORTEXHR TASK 9 - CHATBOT SERVICE
# CONFIDENCE THRESHOLD + SAFE FALLBACK
# ==========================================

import joblib
import re
import requests
import csv
from collections import defaultdict
from datetime import datetime

from pathlib import Path
try:
    from .chatbot_faq import get_faq_answer
except ImportError:
    from chatbot_faq import get_faq_answer


    # TASK 10 - Conversation Memory

SESSIONS = {}

MOCK_HR_URL = "http://127.0.0.1:9000"

# Conversation memory functions
def get_session(session_id):

    if session_id not in SESSIONS:
        SESSIONS[session_id] = {
            "history": [],
            "employee_id": None,
            "last_intent": None,
            "updated_at": None
        }

    return SESSIONS[session_id]


def save_conversation(session_id, message, response):

    session = get_session(session_id)

    session["history"].append({
        "user": message,
        "assistant": response
    })

    session["history"] = session["history"][-10:]

    session["updated_at"] = datetime.now().isoformat()


# Load trained model
BASE_DIR = Path(__file__).resolve().parent

# Load employee information
EMPLOYEE_FILE = (
    BASE_DIR.parent.parent
    / "mock_services"
    / "mock_data"
    / "employees.csv"
)

with open(EMPLOYEE_FILE, "r", encoding="utf-8") as file:
    EMPLOYEES = list(csv.DictReader(file))

# Create employee name lookup
EMPLOYEE_NAMES = {
    emp["full_name"].lower(): emp["employee_id"]
    for emp in EMPLOYEES
}

MODEL_PATH = BASE_DIR / "models" / "chatbot_nlu_model.pkl"

saved_data = joblib.load(MODEL_PATH)

vectorizer = saved_data["vectorizer"]
model = saved_data["model"]


# Confidence threshold (initial value)
CONFIDENCE_THRESHOLD = 0.40

FALLBACK_MESSAGE = (
    "I'm sorry, I'm not sure about that. "
    "Please contact your HR department for assistance."
)


def clean_text(text):

    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def chat(message):

    if not isinstance(message, str) or not message.strip():
        return {
            "intent": None,
            "confidence": 0.0,
            "reply": "Please enter a valid question.",
            "fallback": True
        }

    cleaned_message = clean_text(message)

    # Handle common greetings directly
    greetings = {
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening"
    }
    if cleaned_message in greetings:
        return {
            "intent": "greet",
            "confidence": 1.0,
            "reply": "Hello! Welcome to CortexHR. How can I help you with your HR-related questions today?",
            "fallback": False
        }

    # Convert message into TF-IDF features
    features = vectorizer.transform([cleaned_message])

    # Predict intent and probability
    probabilities = model.predict_proba(features)[0]

    best_index = probabilities.argmax()

    intent = model.classes_[best_index]

    confidence = float(probabilities[best_index])

   # ==========================================
    # 1. CONFIDENCE VALIDATION
    # ==========================================

    if confidence < CONFIDENCE_THRESHOLD:

        return {
            "intent": intent,
            "confidence": round(confidence, 4),
            "reply": FALLBACK_MESSAGE,
            "fallback": True
        }

    # ==========================================
    # 2. FAQ RESPONSE
    # ==========================================

    answer = get_faq_answer(cleaned_message, intent)

    if answer is not None:

        return {
            "intent": intent,
            "confidence": round(confidence, 4),
            "reply": answer,
            "fallback": False
        }

    # ==========================================
    # 3. SAFE FALLBACK
    # ==========================================

    return {
        "intent": intent,
        "confidence": round(confidence, 4),
        "reply": FALLBACK_MESSAGE,
        "fallback": True
    }
