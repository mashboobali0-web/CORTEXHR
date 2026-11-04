CortexHR – Task 11

Resume Ranking Misclassification Analysis

Objective

Identify candidates who received high human suitability scores but were ranked outside the AI's Top 5.

Results

Five misranked resumes were identified.

All five received a human suitability score of 5/5 and were classified as Strong match.

Analysis

1. RES-0166: Despite 100% required skill coverage, the AI ranked this candidate sixth.

2. RES-0091: The candidate achieved 100% required skill coverage but ranked eighth. Text similarity may not fully represent human judgement.

3. RES-0154: The candidate had 100% nice-to-have skill coverage but ranked ninth.

4. RES-0012: The candidate achieved 80% required skill coverage but ranked seventh. Alternative skill terminology may have affected matching.

5. RES-0088: Despite 100% required skill coverage, the candidate ranked ninth.

Common Causes

- TF-IDF limitations.
- Differences in skill terminology.
- Incomplete skill extraction.
- Fixed scoring weights.
- Difference between automated similarity and human judgement.

Improvements

- Expand the skill dictionary.
- Recognize synonyms and related technologies.
- Improve semantic text matching.
- Evaluate alternative scoring weights.
- Keep human review in the recruitment process.

Conclusion

The analysis demonstrates that high skill coverage does not always result in a high AI ranking. Human judgement can identify suitable candidates whom automated ranking systems miss.

The ranking engine should therefore assist recruiters rather than independently determine hiring decisions.