Final Challenge — Fairness Monitoring Improvement

Developer: Mashboob Ali
Branch: final-challenge/fairness-monitoring

1. Improvement Selected

I selected fairness monitoring because responsible HR AI should identify potential fairness concerns and communicate them clearly to HR users.

2. Problem Identified

The existing Task 18 monitoring report showed:

- Overall status: ALERT
- Fairness status: REVIEW
- Gender pay gap: 5.72%
- Age pay gap: 77.63%

These findings needed a clear, reusable alert utility.

3. Solution Implemented

I independently developed "fairness_alert.py".

The utility:

- Reads the Task 18 monitoring JSON.
- Displays monitoring and fairness status.
- Reports gender and age pay-gap percentages.
- Generates a warning when fairness review is required.
- Reminds users that pay gaps do not automatically prove discrimination.

4. Testing Results

The utility executed successfully using the existing monitoring report.

Observed output:

- Overall monitoring status: ALERT
- Fairness status: REVIEW
- Gender pay gap: 5.72%
- Age pay gap: 77.63%

5. Why I Selected This Improvement

I selected this improvement because fairness and transparency are important when AI systems support HR decisions. A clear warning helps prevent users from treating model outputs as unquestionable decisions.

6. Limitations

This utility reports existing audit findings. It does not independently calculate pay gaps, establish their causes or prove discrimination.

Further statistical investigation and human review are necessary.