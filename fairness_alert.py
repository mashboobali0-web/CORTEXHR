import json
import sys
from pathlib import Path


def generate_fairness_alert(file_path):
    path = Path(file_path)

    if not path.exists():
        print(f"Error: File not found: {path}")
        return

    with path.open("r", encoding="utf-8") as file:
        report = json.load(file)

    print("\n===== CORTEXHR FAIRNESS ALERT =====")

    print("Overall monitoring status:",
          report.get("overall_status", "UNKNOWN"))

    print("Fairness status:",
          report.get("fairness_status", "UNKNOWN"))

    gender_gap = report.get("gender_pay_gap_percentage")
    age_gap = report.get("age_pay_gap_percentage")

    if gender_gap is not None:
        print(f"Gender pay gap: {gender_gap}%")

    if age_gap is not None:
        print(f"Age pay gap: {age_gap}%")

    if report.get("fairness_status") == "REVIEW":
        print("\nWARNING: Fairness review is required.")
        print("HR teams should investigate the reported pay gaps.")

    print("\nThese findings do not automatically prove discrimination.")
    print("Human review is required before making HR decisions.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python fairness_alert.py <monitoring_summary.json>")
    else:
        generate_fairness_alert(sys.argv[1])