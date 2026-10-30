from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/v1/health")
    assert response.status_code == 200


def test_attendance_valid():
    response = client.post(
        "/v1/anomaly/attendance",
        json={
            "employee_id": "EMP001",
            "scheduled_days": 26,
            "present_days": 18,
            "wfh_days": 2,
            "paid_leave_days": 1,
            "unpaid_absence_days": 5,
            "late_arrivals": 8,
            "attendance_rate": 69.23
        }
    )
    assert response.status_code == 200


def test_attendance_invalid():
    response = client.post(
        "/v1/anomaly/attendance",
        json={"employee_id": "EMP001"}
    )
    assert response.status_code == 422


def test_payroll_valid():
    response = client.post(
        "/v1/anomaly/payroll",
        json={
            "employee_id": "EMP002",
            "gross_pay": 50000,
            "total_deductions": 12000,
            "net_pay": 38000
        }
    )
    assert response.status_code == 200


def test_payroll_invalid():
    response = client.post(
        "/v1/anomaly/payroll",
        json={"employee_id": "EMP002"}
    )
    assert response.status_code == 422


def test_attendance_bad_data():
    response = client.post(
        "/v1/anomaly/attendance",
        json={
            "employee_id": "EMP003",
            "scheduled_days": "wrong"
        }
    )
    assert response.status_code == 422