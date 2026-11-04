CortexHR – Resume Ranking API

1. Endpoint

POST /v1/resume/rank

2. Objective

Compare candidate resumes against a job description and return ranked candidates based on text similarity and required skill coverage.

3. Input

The API accepts:

- Job ID or job description.
- Required skills.
- Nice-to-have skills.
- Candidate resume text.
- Candidate resume ID.

4. Processing

1. Validate the input.
2. Extract relevant skills.
3. Convert text into TF-IDF vectors.
4. Calculate cosine similarity.
5. Calculate required skill overlap.
6. Calculate the combined ranking score.
7. Rank candidates by score.

5. Output

For each candidate, return:

- Resume ID.
- TF-IDF similarity score.
- Required skill overlap.
- Matched skills.
- Final ranking score.
- Candidate rank.

6. Scoring Formula

Final Score = (0.60 × TF-IDF Similarity) + (0.40 × Skill Overlap)

These weights are experimental and require further validation.

7. Fairness and Privacy

The ranking system must not use:

- Candidate name.
- Gender.
- Age.
- Email.
- College tier.
- Photograph.

Experience should be available for contextual human review rather than automatically determining candidate rank.

8. Evaluation

- Total resumes: 185
- Total job descriptions: 10
- Total comparisons: 1,850
- Human-labelled comparisons: 555
- Top-5 hits: 48
- Top-5 precision: 96%
- Human shortlist recall: 50.53%

9. Limitations

TF-IDF may fail to understand synonyms and contextual meaning. Skill extraction may miss relevant skills. Human review is necessary before hiring decisions.

10. Conclusion

The resume ranking engine provides an explainable initial candidate ranking using text similarity and skill matching. It supports recruiters but does not replace human judgement.