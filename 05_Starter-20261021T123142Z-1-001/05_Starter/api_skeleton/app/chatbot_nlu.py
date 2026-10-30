# ==========================================
# CORTEXHR - TASK 9
# HR CHATBOT INTENT CLASSIFICATION
# TF-IDF + LOGISTIC REGRESSION
# ==========================================

import pandas as pd
import re
import joblib
import matplotlib.pyplot as plt

from chatbot_service import chat

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. FIND DATASETS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[4]

DATA_FOLDER = next(
    PROJECT_ROOT.glob("03_Data-*/03_Data/csv"),
    None
)

if DATA_FOLDER is None:
    raise FileNotFoundError("Dataset folder not found!")

TRAIN_FILE = DATA_FOLDER / "chatbot_nlu_training.csv"
TEST_FILE = DATA_FOLDER / "chatbot_test_set.csv"

print("Training file:", TRAIN_FILE)
print("Testing file:", TEST_FILE)

# ==========================================
# 2. LOAD DATASETS
# ==========================================

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

print("\nTraining records:", len(train_df))
print("Testing records:", len(test_df))

# ==========================================
# 3. CLEAN TEXT
# ==========================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"\s+", " ", text)

    text = text.strip()

    return text


train_df["clean_text"] = train_df["text"].apply(clean_text)
test_df["clean_text"] = test_df["text"].apply(clean_text)

print("\nText cleaning completed!")

# ==========================================
# 4. PREPARE FEATURES
# ==========================================

X_train = train_df["clean_text"]
y_train = train_df["intent"]

X_test = test_df["clean_text"]
y_test = test_df["expected_intent"]

# ==========================================
# 5. TF-IDF VECTORIZATION
# ==========================================

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=10000,
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)

X_test_tfidf = vectorizer.transform(X_test)

print("\nTF-IDF conversion completed!")

print("Training matrix:", X_train_tfidf.shape)
print("Testing matrix:", X_test_tfidf.shape)

# ==========================================
# 6. TRAIN LOGISTIC REGRESSION
# ==========================================

model = LogisticRegression(
    max_iter=2000,
    random_state=42
)

model.fit(X_train_tfidf, y_train)

print("\nModel training completed!")

# ==========================================
# 7. PREDICTION
# ==========================================

predictions = model.predict(X_test_tfidf)

# ==========================================
# 8. ACCURACY
# ==========================================

accuracy = accuracy_score(y_test, predictions)

print("\n========== MODEL ACCURACY ==========")

print(f"Accuracy: {accuracy * 100:.2f}%")

# ==========================================
# 9. CLASSIFICATION REPORT
# ==========================================

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

# ==========================================
# 10. CONFUSION MATRIX
# ==========================================

labels = sorted(set(y_test) | set(predictions))

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

results_folder = Path(__file__).parent / "results"

results_folder.mkdir(exist_ok=True)

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

cm_df.to_csv(results_folder / "confusion_matrix.csv")

print("\nConfusion matrix saved!")

# ==========================================
# 11. SAVE MODEL
# ==========================================

model_folder = Path(__file__).parent / "models"

model_folder.mkdir(exist_ok=True)

joblib.dump(
    {
        "vectorizer": vectorizer,
        "model": model
    },
    model_folder / "chatbot_nlu_model.pkl"
)

print("\nModel saved successfully!")

print("\n========== TASK 9 TRAINING COMPLETE ==========")