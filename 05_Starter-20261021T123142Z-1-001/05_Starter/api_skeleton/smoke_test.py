import json
import requests
from pathlib import Path

BASE_URL = "https://cortexhr-api-p3am.onrender.com"

# Load actual attrition feature names
BASE_DIR = Path(__file__).resolve().parent
FEATURE_FILE = BASE_DIR / "app" / "models" / "attrition_v2_features.json"

with open(FEATURE_FILE, "r") as file:
    attrition_features = json.load(file)

# Sample attrition input using the saved feature list
attrition_input = {
    feature: 0
    for feature in attrition_features
}

# All API tests
tests = [
    {
        "name": "Health",
        "method": "GET",
        "url": "/v1/health"
    },
    {
        "name": "Attendance Anomaly",
        "method": "POST",
        "url": "/v1/anomaly/attendance",
        "json": {
            "employee_id": "EMP-SMOKE-001",
            "scheduled_days": 22,
            "present_days": 20,
            "wfh_days": 2,
            "paid_leave_days": 0,
            "unpaid_absence_days": 0,
            "late_arrivals": 1,
            "attendance_rate": 0.91
        }
    },
    {
        "name": "Payroll Anomaly",
        "method": "POST",
        "url": "/v1/anomaly/payroll",
        "json": {
            "employee_id": "EMP-SMOKE-002",
            "gross_pay": 50000,
            "total_deductions": 5000,
            "net_pay": 45000
        }
    },
    {
        "name": "Attrition Prediction",
        "method": "POST",
        "url": "/v1/attrition/predict",
        "json": {
            "employee_id": "EMP-SMOKE-003",
            "features": attrition_input
        }
    },
    {
        "name": "Chatbot",
        "method": "POST",
        "url": "/v1/chatbot/chat",
        "json": {
            "message": "Hello",
            "session_id": "smoke-test-session"
        }
    },
    {
        "name": "Pay-Band Prediction",
        "method": "POST",
        "url": "/v1/payband/predict",
        "json": {
            "role_id": "ROLE-001",
            "job_level": "Junior",
            "prior_experience_years": 2,
            "work_location": "Kerala",
            "highest_education": "Bachelor's",
            "skills_count": 8,
            "market_index": 1.0
        }
    },
    {
        "name": "Resume Ranking",
        "method": "POST",
        "url": "/v1/resume/rank",
        "json": {
            "job_id": "J01",
            "top_k": 3
        }
    },
    {
        "name": "Workforce Forecast",
        "method": "GET",
        "url": "/v1/forecast/predict",
        "params": {
            "department_id": "ALL",
            "metric": "headcount_end"
        }
    }
]

print("\n========== CORTEXHR SMOKE TEST ==========\n")

passed = 0
failed = 0

for test in tests:
    try:
        response = requests.request(
            method=test["method"],
            url=BASE_URL + test["url"],
            json=test.get("json"),
            params=test.get("params"),
            timeout=30
        )

        if response.status_code == 200:
            print(f"PASS: {test['name']} - HTTP {response.status_code}")
            passed += 1
        else:
            print(f"FAIL: {test['name']} - HTTP {response.status_code}")
            print(response.text)
            failed += 1

    except requests.RequestException as error:
        print(f"ERROR: {test['name']} - {error}")
        failed += 1

print("\n========== TEST SUMMARY ==========")
print(f"Passed: {passed}")
print(f"Failed: {failed}")
print(f"Total:  {passed + failed}")

if failed == 0:
    print("\nALL SMOKE TESTS PASSED!")
else:
    print("\nSOME TESTS NEED ATTENTION.")