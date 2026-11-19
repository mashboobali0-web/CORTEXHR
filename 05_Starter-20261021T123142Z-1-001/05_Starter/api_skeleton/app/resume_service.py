import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# =====================================
# DATASET LOCATION
# =====================================

PROJECT_DIR = Path(__file__).resolve().parents[4]

DATASET_DIR = (
    PROJECT_DIR
    / "03_Data-20261021T123140Z-1-001"
    / "03_Data"
    / "csv"
)


# =====================================
# LOAD DATASETS
# =====================================

jobs = pd.read_csv(DATASET_DIR / "job_descriptions.csv")
resumes = pd.read_csv(DATASET_DIR / "resumes.csv")
labels = pd.read_csv(DATASET_DIR / "resume_job_labels.csv")


# =====================================
# SKILL EXTRACTION
# =====================================

known_skills = set()

for column in ["required_skills", "nice_to_have_skills"]:

    for value in jobs[column].dropna():

        for skill in str(value).split(";"):

            if skill.strip():
                known_skills.add(skill.strip().lower())


def extract_skills(skills, resume_text):

    text = (
        str(skills) + " " + str(resume_text)
    ).lower()

    extracted = set()

    for skill in known_skills:

        pattern = (
            r"(?<!\w)"
            + re.escape(skill)
            + r"(?!\w)"
        )

        if re.search(pattern, text):
            extracted.add(skill)

    return extracted


# =====================================
# PREPARE RESUME FEATURES
# =====================================

resume_features = []

for _, row in resumes.iterrows():

    skills = extract_skills(
        row["skills"],
        row["resume_text"]
    )

    resume_features.append({
        "resume_id": str(row["resume_id"]),
        "extracted_skills": skills
    })


features_df = pd.DataFrame(resume_features)


# =====================================
# PREPARE JOB TEXT
# =====================================

job_texts = []

for _, row in jobs.iterrows():

    text = (
        str(row["job_title"]) + " "
        + str(row["required_skills"]) + " "
        + str(row["nice_to_have_skills"]) + " "
        + str(row["description_text"])
    )

    job_texts.append(text)


# =====================================
# PREPARE PRIVACY-CONSCIOUS RESUME TEXT
# =====================================

resume_texts = []

for _, row in resumes.iterrows():

    text = (
        str(row["skills"]) + " "
        + str(row["current_title"]) + " "
        + str(row["certifications"])
    )

    resume_texts.append(text)


# =====================================
# TF-IDF MODEL
# =====================================

vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

job_vectors = vectorizer.fit_transform(job_texts)

resume_vectors = vectorizer.transform(resume_texts)


# =====================================
# RESUME RANKING FUNCTION
# =====================================

def rank_resumes(job_id: str, top_k: int = 5):

    matching_jobs = jobs[
        jobs["job_id"].astype(str) == str(job_id)
    ]

    if matching_jobs.empty:
        raise ValueError("Job ID not found")

    job_index = matching_jobs.index[0]

    job = matching_jobs.iloc[0]

    similarity_matrix = cosine_similarity(
        job_vectors[job_index],
        resume_vectors
    )[0]

    required_skills = [
        skill.strip().lower()
        for skill in str(job["required_skills"]).split(";")
        if skill.strip()
    ]

    ranking_results = []

    for resume_index, resume in resumes.iterrows():

        candidate_skills = set(
            features_df.iloc[resume_index]["extracted_skills"]
        )

        matched_skills = [
            skill
            for skill in required_skills
            if skill in candidate_skills
        ]

        skill_score = (
            len(matched_skills) / len(required_skills)
            if required_skills else 0
        )

        tfidf_score = float(
            similarity_matrix[resume_index]
        )

        final_score = (
            0.60 * tfidf_score
            + 0.40 * skill_score
        )

        ranking_results.append({

            "job_id": str(job_id),

            "resume_id": str(
                resume["resume_id"]
            ),

            "tfidf_score": round(tfidf_score, 4),

            "skill_score": round(skill_score, 4),

            "matched_skills": matched_skills,

            "final_score": round(final_score, 4)
        })

    ranking_results.sort(
        key=lambda x: x["final_score"],
        reverse=True
    )

    for rank, result in enumerate(
        ranking_results[:top_k],
        start=1
    ):
        result["rank"] = rank

    return ranking_results[:top_k]


print("Resume ranking service loaded successfully.")
print("Jobs:", len(jobs))
print("Resumes:", len(resumes))
print("Human evaluation records:", len(labels))