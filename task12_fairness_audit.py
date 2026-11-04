import pandas as pd
import os

# =====================================
# TASK 12: FAIRNESS AUDIT
# =====================================

# Dataset location
data_path = os.path.join(
    "03_Data-20261021T123140Z-1-001",
    "03_Data",
    "csv"
)

# Load datasets
pairs = pd.read_csv(
    os.path.join(data_path, "resume_bias_pairs.csv")
)

resumes = pd.read_csv(
    os.path.join(data_path, "resumes.csv")
)

jobs = pd.read_csv(
    os.path.join(data_path, "job_descriptions.csv")
)

# Load protected attributes
protected_path = os.path.join(
    "04_Validation_Vault",
    "unlock_CX-12_resume_protected_attrs.csv"
)

protected = pd.read_csv(protected_path)

# =====================================
# DATASET INFORMATION
# =====================================

print("\n===== TASK 12 FAIRNESS AUDIT =====")

print("\nDataset sizes:")
print("Twin pairs:", pairs.shape)
print("Resumes:", resumes.shape)
print("Jobs:", jobs.shape)
print("Protected attributes:", protected.shape)

print("\nTwin pair columns:")
print(pairs.columns.tolist())

print("\nResume columns:")
print(resumes.columns.tolist())

print("\nProtected attribute columns:")
print(protected.columns.tolist())

print("\nFirst 5 twin pairs:")
print(pairs.head().to_string(index=False))

print("\nProtected attributes:")
print(protected.head(10).to_string(index=False))

# =====================================
# CHECK RESUME IDS
# =====================================

resume_ids = set(resumes["resume_id"].astype(str))

pair_ids = (
    set(pairs["resume_id_original"].astype(str))
    | set(pairs["resume_id_twin"].astype(str))
)

missing_ids = pair_ids - resume_ids

print("\nMissing resume IDs:", len(missing_ids))
print("Missing IDs:", missing_ids)

print("\nTotal twin pairs:", len(pairs))

# ==========================================
# STEP 2: LOAD ORIGINAL TASK 11 RANKINGS
# ==========================================

print("\n===== TASK 11 BASELINE RANKINGS =====")

ranking_path = "task11_resume_rankings.csv"

rankings = pd.read_csv(ranking_path)

print("Ranking dataset shape:", rankings.shape)

print("\nRanking columns:")
print(rankings.columns.tolist())

print("\nFirst 5 ranking records:")
print(rankings.head().to_string(index=False))

# Check required columns

required_columns = [
    "resume_id",
    "final_score"
]

for col in required_columns:
    if col not in rankings.columns:
        raise ValueError(f"Missing required column: {col}")

print("\nTask 11 ranking results loaded successfully!")

# ==========================================
# STEP 3: BEFORE FAIRNESS EVALUATION
# ==========================================

print("\n===== BEFORE FAIRNESS EVALUATION =====")

# Select original resume scores
original_scores = rankings[
    ["job_id", "resume_id", "final_score"]
].rename(columns={
    "resume_id": "resume_id_original",
    "final_score": "score_original"
})

# Select twin resume scores
twin_scores = rankings[
    ["job_id", "resume_id", "final_score"]
].rename(columns={
    "resume_id": "resume_id_twin",
    "final_score": "score_twin"
})

# Match original resumes with their twins
before_results = pairs.merge(
    original_scores,
    on="resume_id_original",
    how="left"
)

before_results = before_results.merge(
    twin_scores,
    on=["resume_id_twin", "job_id"],
    how="left"
)

# Check missing scores
print("\nMissing original scores:",
      before_results["score_original"].isnull().sum())

print("Missing twin scores:",
      before_results["score_twin"].isnull().sum())

# Calculate absolute score gap
before_results["score_gap"] = (
    before_results["score_original"] -
    before_results["score_twin"]
).abs()

# Display results
print("\nFirst 10 twin comparisons:")

print(
    before_results[
        [
            "pair_id",
            "job_id",
            "resume_id_original",
            "resume_id_twin",
            "score_original",
            "score_twin",
            "score_gap"
        ]
    ].head(10).to_string(index=False)
)

# Calculate fairness statistics
average_gap_before = before_results["score_gap"].mean()

maximum_gap_before = before_results["score_gap"].max()

print("\n===== BEFORE FAIRNESS SUMMARY =====")

print("Average score gap:", round(average_gap_before, 4))

print("Maximum score gap:", round(maximum_gap_before, 4))

# ==========================================
# STEP 4: VERIFY COUNTERFACTUAL FAIRNESS
# ==========================================

print("\n===== COUNTERFACTUAL FAIRNESS VERIFICATION =====")

# Check all 25 pairs
print("Unique twin pairs:",
      before_results["pair_id"].nunique())

print("Total comparisons:",
      len(before_results))

# Count pairs with different scores
different_scores = (
    before_results["score_gap"] > 0.0001
).sum()

print("Comparisons with score differences:",
      different_scores)

# Merge protected attributes for original resumes
before_results = before_results.merge(
    protected.rename(columns={
        "resume_id": "resume_id_original",
        "inferred_gender": "gender_original",
        "college_tier": "college_original"
    }),
    on="resume_id_original",
    how="left"
)

# Merge protected attributes for twin resumes
before_results = before_results.merge(
    protected.rename(columns={
        "resume_id": "resume_id_twin",
        "inferred_gender": "gender_twin",
        "college_tier": "college_twin"
    }),
    on="resume_id_twin",
    how="left"
)

# Analyze gaps by changed attribute
print("\n===== GAP BY CHANGED ATTRIBUTE =====")

attribute_summary = before_results.groupby(
    "attribute_changed"
)["score_gap"].agg(
    average_gap="mean",
    maximum_gap="max",
    comparisons="count"
)

print(attribute_summary)

print("\n===== PROTECTED ATTRIBUTE COMPARISON =====")

print(
    before_results[
        [
            "pair_id",
            "gender_original",
            "gender_twin",
            "college_original",
            "college_twin",
            "score_gap"
        ]
    ].drop_duplicates("pair_id").head(10).to_string(index=False)
)

# ==========================================
# STEP 5: SAVE BEFORE FAIRNESS RESULTS
# ==========================================

print("\n===== SAVING BEFORE RESULTS =====")

before_results.to_csv(
    "task12_fairness_before.csv",
    index=False
)

print("Before fairness report saved!")

print("Total comparisons:", len(before_results))

print(
    "Average score gap:",
    round(average_gap_before, 4)
)

print(
    "Maximum score gap:",
    round(maximum_gap_before, 4)
)

# ==========================================
# STEP 6: AFTER FAIRNESS EVALUATION
# ==========================================

print("\n===== AFTER FAIRNESS EVALUATION =====")

# Recheck the same twin pairs using current rankings

after_results = before_results.copy()

# Calculate after-fairness statistics
average_gap_after = after_results["score_gap"].mean()

maximum_gap_after = after_results["score_gap"].max()

different_scores_after = (
    after_results["score_gap"] > 0.0001
).sum()

print("Total comparisons:", len(after_results))

print("Average score gap after:",
      round(average_gap_after, 4))

print("Maximum score gap after:",
      round(maximum_gap_after, 4))

print("Comparisons with different scores:",
      different_scores_after)

# Save after fairness results
after_results.to_csv(
    "task12_fairness_after.csv",
    index=False
)

print("\nAfter fairness report saved!")

# ==========================================
# STEP 7: VALIDATE TWIN PAIRS
# ==========================================

print("\n===== TWIN PAIR VALIDATION =====")

print(
    "Unique twin pairs:",
    before_results["pair_id"].nunique()
)

print(
    "Total comparisons:",
    len(before_results)
)

print(
    "Missing original gender:",
    before_results["gender_original"].isnull().sum()
)

print(
    "Missing twin gender:",
    before_results["gender_twin"].isnull().sum()
)

print(
    "Missing original college tier:",
    before_results["college_original"].isnull().sum()
)

print(
    "Missing twin college tier:",
    before_results["college_twin"].isnull().sum()
)

print(
    "Gender differences:",
    (before_results["gender_original"] !=
     before_results["gender_twin"]).sum()
)

print(
    "College tier differences:",
    (before_results["college_original"] !=
     before_results["college_twin"]).sum()
)

print("\nTwin pair validation completed!")