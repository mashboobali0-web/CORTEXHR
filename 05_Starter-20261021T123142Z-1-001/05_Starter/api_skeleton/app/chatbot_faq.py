# =====================================
# CORTEXHR TASK 9 - FAQ RESPONSE SYSTEM
# =====================================

import pandas as pd

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Locate FAQ dataset
PROJECT_ROOT = Path(__file__).resolve().parents[4]

DATA_FOLDER = next(
    PROJECT_ROOT.glob("03_Data-*/03_Data/csv"),
    None
)

if DATA_FOLDER is None:
    raise FileNotFoundError("FAQ dataset folder not found")

FAQ_FILE = DATA_FOLDER / "hr_faq.csv"

# Load FAQ
faq_df = pd.read_csv(FAQ_FILE)

faq_df["question"] = faq_df["question"].fillna("").astype(str)
faq_df["category"] = faq_df["category"].fillna("").astype(str)

# Intent to FAQ category mapping
INTENT_CATEGORY = {
    "hr_policy_leave": ["Leave"],
    "leave_balance": ["Leave"],
    "apply_leave_howto": ["Leave"],
    "working_hours": ["Working time"],
    "salary_band_query": ["Pay"],
    "payslip_date": ["Pay"],
    "payslip_status": ["Pay"],
    "payroll_flags": ["Pay"],
    "pf_info": ["Statutory"],
    "tax_declaration": ["Statutory"],
    "insurance_benefits": ["Benefits"],
    "notice_period_policy": ["Exit"],
    "probation_policy": ["Policy"],
    "wfh_policy": ["Policy"],
    "reimbursement_policy": ["Expenses"],
    "who_to_contact": ["Contacts"]
}

# Prepare FAQ vectorizer
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    lowercase=True
)

faq_vectors = vectorizer.fit_transform(
    faq_df["question"]
)


def get_faq_answer(message, intent):

    categories = INTENT_CATEGORY.get(intent, [])

    if not categories:
        return None

    # Filter FAQs by category
    candidates = faq_df[
        faq_df["category"].str.lower().isin(
            [category.lower() for category in categories]
        )
    ]

    if candidates.empty:
        return None

    # Find closest FAQ question
    candidate_vectors = vectorizer.transform(
        candidates["question"]
    )

    message_vector = vectorizer.transform([message])

    similarities = cosine_similarity(
        message_vector,
        candidate_vectors
    )[0]

    best_index = similarities.argmax()
    best_score = similarities[best_index]

    # Safe FAQ matching threshold
    if best_score < 0.15:
        return None

    answer = candidates.iloc[best_index]["answer"]

    return answer