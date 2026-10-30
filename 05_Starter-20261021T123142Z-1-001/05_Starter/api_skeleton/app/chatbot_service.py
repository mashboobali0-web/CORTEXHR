# ==========================================
# CORTEXHR TASK 9 - CHATBOT SERVICE
# CONFIDENCE THRESHOLD + SAFE FALLBACK
# ==========================================

import joblib
import re

from pathlib import Path
try:
    from .chatbot_faq import get_faq_answer
except ImportError:
    from chatbot_faq import get_faq_answer


# Load trained model
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "chatbot_nlu_model.pkl"

saved_data = joblib.load(MODEL_PATH)

vectorizer = saved_data["vectorizer"]
model = saved_data["model"]


# Confidence threshold (initial value)
CONFIDENCE_THRESHOLD = 0.45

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

    # Convert message into TF-IDF features
    features = vectorizer.transform([cleaned_message])

    # Predict intent and probability
    probabilities = model.predict_proba(features)[0]

    best_index = probabilities.argmax()

    intent = model.classes_[best_index]

    confidence = float(probabilities[best_index])

    # Find FAQ answer first
    answer = get_faq_answer(cleaned_message, intent)

# If FAQ answer is found, return it
    if answer is not None:
      return {
        "intent": intent,
        "confidence": round(confidence, 4),
        "reply": answer,
        "fallback": False
    }

# Safe fallback if FAQ is not found
    if confidence < CONFIDENCE_THRESHOLD:
      return {
        "intent": intent,
        "confidence": round(confidence, 4),
        "reply": FALLBACK_MESSAGE,
        "fallback": True
    }

    if answer is None:

        return {
            "intent": intent,
            "confidence": round(confidence, 4),
            "reply": FALLBACK_MESSAGE,
            "fallback": True
        }

    return {
        "intent": intent,
        "confidence": round(confidence, 4),
        "reply": answer,
        "fallback": False
    }