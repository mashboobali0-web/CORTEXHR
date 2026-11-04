import pandas as pd
import os

# Dataset folder
data_path = "03_Data-20261021T123140Z-1-001/03_Data/csv"

# Load datasets
jobs = pd.read_csv(os.path.join(data_path, "job_descriptions.csv"))
resumes = pd.read_csv(os.path.join(data_path, "resumes.csv"))
labels = pd.read_csv(os.path.join(data_path, "resume_job_labels.csv"))

# Display dataset information
print("\n===== JOB DESCRIPTIONS =====")
print(jobs.head())
print("\nColumns:", jobs.columns.tolist())

print("\n===== RESUMES =====")
print(resumes.head())
print("\nColumns:", resumes.columns.tolist())

print("\n===== RESUME JOB LABELS =====")
print(labels.head())
print("\nColumns:", labels.columns.tolist())

# Dataset sizes
print("\n===== DATASET SIZES =====")
print("Jobs:", jobs.shape)
print("Resumes:", resumes.shape)
print("Labels:", labels.shape)



# Read 5 resumes and 3 job descriptions
# =====================================

pd.set_option("display.max_colwidth", 200)

print("\n========== 3 JOB DESCRIPTIONS ==========")

for _, row in jobs.head(3).iterrows():

    print("\nJob ID:", row["job_id"])
    print("Job Title:", row["job_title"])
    print("Minimum Experience:", row["min_experience_years"])
    print("Required Skills:", row["required_skills"])
    print("Nice to Have:", row["nice_to_have_skills"])
    print("Description:", row["description_text"])


print("\n========== 5 RESUMES ==========")

for _, row in resumes.head(5).iterrows():

    print("\nResume ID:", row["resume_id"])
    print("Experience:", row["total_experience_years"])
    print("Skills:", row["skills"])
    print("Resume Text:", row["resume_text"])

    import re

# =====================================
# SKILL AND EXPERIENCE EXTRACTION
# =====================================

def extract_skills(resume_skills, resume_text, known_skills):

    text = str(resume_skills) + " " + str(resume_text)
    text = text.lower()

    extracted = set()

    for skill in known_skills:

        skill_clean = str(skill).strip().lower()

        if not skill_clean:
            continue

        pattern = r'(?<!\w)' + re.escape(skill_clean) + r'(?!\w)'

        if re.search(pattern, text):
            extracted.add(skill_clean)

    return sorted(extracted)


def extract_experience(experience, resume_text):

    # First use the structured experience column
    if pd.notna(experience):
        try:
            return float(experience)
        except (ValueError, TypeError):
            pass

    # Fallback: search resume text
    text = str(resume_text)

    matches = re.findall(
        r'(\d+(?:\.\d+)?)\s*\+?\s*years?',
        text.lower()
    )

    if matches:
        return max(float(x) for x in matches)

    return 0.0


# Collect skills from job descriptions
known_skills = set()

for column in ["required_skills", "nice_to_have_skills"]:

    for value in jobs[column].dropna():

        for skill in str(value).split(";"):
            if skill.strip():
                known_skills.add(skill.strip().lower())


# Extract information from resumes
resume_features = []

for _, row in resumes.iterrows():

    skills = extract_skills(
        row["skills"],
        row["resume_text"],
        known_skills
    )

    experience = extract_experience(
        row["total_experience_years"],
        row["resume_text"]
    )

    resume_features.append({
        "resume_id": row["resume_id"],
        "extracted_skills": skills,
        "experience_years": experience
    })


features_df = pd.DataFrame(resume_features)

print("\n===== EXTRACTED RESUME FEATURES =====")

print(features_df.head(10).to_string(index=False))

print("\nTotal resumes processed:", len(features_df))

import pandas as pd
import os
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity



# =====================================
# RESUME JOB MATCHING
# =====================================

# Prepare job text
job_texts = []

for _, row in jobs.iterrows():

    text = (
        str(row["job_title"]) + " " +
        str(row["required_skills"]) + " " +
        str(row["nice_to_have_skills"]) + " " +
        str(row["description_text"])
    )

    job_texts.append(text)


# Prepare privacy-conscious resume text.
# Do not use names, emails, cities or college tiers.
resume_texts = []

for _, row in resumes.iterrows():

    text = (
        str(row["skills"]) + " " +
        str(row["current_title"]) + " " +
        str(row["certifications"])
    )

    resume_texts.append(text)


# Convert text into TF-IDF vectors
vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

job_vectors = vectorizer.fit_transform(job_texts)
resume_vectors = vectorizer.transform(resume_texts)


# Calculate cosine similarity
similarity_matrix = cosine_similarity(
    job_vectors,
    resume_vectors
)


# Calculate skill overlap
ranking_results = []

for job_index, job in jobs.iterrows():

    required_skills = [
        skill.strip().lower()
        for skill in str(job["required_skills"]).split(";")
        if skill.strip()
    ]

    for resume_index, resume in resumes.iterrows():

        candidate_skills = set(
            features_df.iloc[resume_index]["extracted_skills"]
        )

        matched_skills = [
            skill for skill in required_skills
            if skill in candidate_skills
        ]

        skill_score = (
            len(matched_skills) / len(required_skills)
            if required_skills else 0
        )

        tfidf_score = similarity_matrix[
            job_index, resume_index
        ]

        # Initial experimental scoring weights
        final_score = (
            0.60 * tfidf_score +
            0.40 * skill_score
        )

        ranking_results.append({

            "job_id": job["job_id"],
            "resume_id": resume["resume_id"],
            "tfidf_score": round(tfidf_score, 4),
            "skill_score": round(skill_score, 4),
            "matched_skills": ", ".join(matched_skills),
            "final_score": round(final_score, 4)

        })


# Create ranking dataframe
ranking_df = pd.DataFrame(ranking_results)

# Rank candidates separately for each job
ranking_df["rank"] = (
    ranking_df.groupby("job_id")["final_score"]
    .rank(method="first", ascending=False)
    .astype(int)
)

ranking_df = ranking_df.sort_values(
    ["job_id", "rank"]
)


print("\n===== RESUME RANKING RESULTS =====")

print(ranking_df.head(20).to_string(index=False))


# Save results
ranking_df.to_csv(
    "task11_resume_rankings.csv",
    index=False
)

print("\nRanking completed successfully!")
print("Total comparisons:", len(ranking_df))
print("Saved: task11_resume_rankings.csv")

# =====================================
#  COMPARE WITH HUMAN JUDGEMENT
# =====================================

# Merge AI ranking with human evaluation
evaluation_df = ranking_df.merge(
    labels,
    on=["resume_id", "job_id"],
    how="inner"
)

# Human shortlist indicator
evaluation_df["human_selected"] = (
    evaluation_df["shortlist"]
    .astype(str)
    .str.strip()
    .str.upper()
    .eq("Y")
)

# Top 5 AI candidates for each job
evaluation_df["ai_top5"] = (
    evaluation_df.groupby("job_id")["final_score"]
    .rank(method="first", ascending=False)
    <= 5
)

# Identify hits
evaluation_df["top5_hit"] = (
    evaluation_df["ai_top5"] &
    evaluation_df["human_selected"]
)

# Calculate metrics
hits = evaluation_df["top5_hit"].sum()

ai_top5_count = evaluation_df["ai_top5"].sum()

human_selected_count = evaluation_df["human_selected"].sum()

precision = (
    hits / ai_top5_count
    if ai_top5_count else 0
)

recall = (
    hits / human_selected_count
    if human_selected_count else 0
)

print("\n===== HUMAN JUDGEMENT EVALUATION =====")

print("Labeled comparisons:", len(evaluation_df))
print("AI Top-5 and Human Shortlist Hits:", hits)
print("AI Top-5 Precision:", round(precision, 4))
print("Human Shortlist Recall:", round(recall, 4))


# Per-job evaluation
print("\n===== JOB-WISE TOP-5 RESULTS =====")

job_report = evaluation_df.groupby("job_id").agg(
    labeled_pairs=("resume_id", "count"),
    human_shortlisted=("human_selected", "sum"),
    top5_hits=("top5_hit", "sum")
).reset_index()

print(job_report.to_string(index=False))

job_report.to_csv(
    "task11_ranking_quality.csv",
    index=False
)

print("\nSaved: task11_ranking_quality.csv")
# =====================================
# STEP 6 - MISRANKING ANALYSIS
# =====================================

# Candidates shortlisted by humans
# but missed by AI Top-5

misranked = evaluation_df[
    (evaluation_df["human_selected"] == True) &
    (evaluation_df["rank"] > 5)
].copy()

# Select five candidates with the highest
# human suitability scores among missed candidates

misranked = misranked.sort_values(
    ["human_suitability_score", "final_score"],
    ascending=[False, False]
).head(5)

# Display important information

print("\n===== FIVE MISRANKED RESUMES =====")

columns_to_show = [
    "job_id",
    "resume_id",
    "rank",
    "final_score",
    "human_suitability_score",
    "required_skill_coverage",
    "nice_skill_coverage",
    "reviewer_note"
]

print(misranked[columns_to_show].to_string(index=False))

# Save misranking analysis
misranked[columns_to_show].to_csv(
    "task11_misranked_resumes.csv",
    index=False
)

print("\nSaved: task11_misranked_resumes.csv")
print("Five misranked resumes identified.")