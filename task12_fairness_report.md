CORTEXHR – TASK 12

Fairness Audit of AI Resume Screener

Project: CortexHR – AI-Powered HR Analytics
Task: 12 – Audit Your Screener for Fairness
Difficulty: Medium to Advanced
Repository: mashboobali0-web/CORTEXHR

1. Objective

The objective of Task 12 was to evaluate whether the AI resume screening system treats candidates fairly when their resumes differ only in protected attributes such as gender and college tier.

Twin resumes were used to measure differences in screening scores.

2. Implementation Workflow

1. Loaded 25 twin resume pairs from "resume_bias_pairs".
2. Loaded Task 11 resume ranking results.
3. Loaded protected attributes from "unlock_CX-12_resume_protected_attrs.csv".
4. Matched original resumes and their twin resumes.
5. Compared their final screening scores.
6. Calculated average and maximum score gaps.
7. Examined differences based on gender and college tier.
8. Saved the before-fairness results.
9. Repeated the evaluation using the unchanged screener.
10. Saved the after-fairness results.

3. Before-Fairness Results

Metric| Result
Total comparisons| 250
Average score gap| 0.0000
Maximum score gap| 0.0000
Comparisons with different scores| 0

Finding: No score differences were observed in the tested twin comparisons.

4. After-Fairness Results

Metric| Before| After
Total comparisons| 250| 250
Average score gap| 0.0000| 0.0000
Maximum score gap| 0.0000| 0.0000
Different scores| 0| 0

The same screener was evaluated again without changing its scoring formula because the initial measured fairness gap was already zero.

Therefore, this is a verification of the existing system, not an experimentally demonstrated improvement following a model modification.

5. Ranking Quality Evaluation

The Task 11 ranking quality dataset was examined.

Metric| Result
Total labeled pairs| 555
Human-shortlisted candidates| 95
Top-5 hits| 48
Overall Recall@5| 50.53%

Recall@5 was calculated as:

48 / 95 × 100 = 50.53%

The ranking formula remained unchanged during Task 12. Therefore, no ranking-quality degradation was introduced by a model modification.

A separate post-audit ranking benchmark was not performed.

6. Technical Implementation

The Task 11 screener uses the following scoring formula:

Final Score = (0.60 × TF-IDF Score) + (0.40 × Skill Score)

The resume text preparation excludes names, emails, cities and college tiers.

The fairness audit additionally examined gender and college-tier attributes using the protected validation dataset.

7. Challenges and Solutions

Challenge 1: Matching original and twin resumes

Solution: Used resume IDs and pair IDs to match the corresponding records.

Challenge 2: Accessing protected attributes

Solution: Loaded the CX-12 validation file and merged protected attributes into the comparison dataset.

Challenge 3: Calculating fairness gaps

Solution: Used absolute score differences between original and twin resumes.

Challenge 4: Understanding zero score gaps

Solution: Verified the comparisons again and confirmed that the tested pairs continued to receive identical scores.

8. Fairness Statement

I tested my AI resume screener using 25 twin resume pairs across 10 job descriptions, producing 250 comparisons.

The evaluation examined gender and college-tier differences. The average and maximum score gaps were both zero before and after verification.

The results indicate that the tested protected-attribute changes did not affect screening scores in this experiment.

However, this does not prove that the complete screening system is free from bias. Other factors, including indirect proxies, dataset representation, skill extraction and ranking quality, may still introduce unfair outcomes.

Further testing with larger and more diverse datasets is necessary before real-world deployment.

9. Personal View: Fairness vs Accuracy

I believe fairness should be an important requirement in AI-based recruitment.

A small reduction in accuracy may sometimes be acceptable if it prevents unfair discrimination against qualified candidates.

However, this trade-off should not be decided by developers alone. Employers, HR professionals, affected candidates and responsible AI experts should participate in evaluating the impact.

An AI system should support fair recruitment rather than automatically decide a candidate's future.

10. Generated Evidence Files

- "task12_fairness_before.csv"
- "task12_fairness_after.csv"
- "task11_ranking_quality.csv"

The before-fairness output is also saved as "task12_fairness_before.csv" in this report's evidence list; the actual script filename should be checked before final submission.

11. Conclusion

Task 12 demonstrated how counterfactual fairness testing can be applied to an AI resume screening system.

The tested twin resumes received identical screening scores, and the existing ranking formula was retained.

This exercise improved my understanding of responsible AI, protected attributes, counterfactual testing and the importance of documenting fairness limitations.