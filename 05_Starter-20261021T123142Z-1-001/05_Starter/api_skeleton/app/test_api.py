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

# ATTRITION API TESTS - TASK 17

def test_attrition_missing_features():
    response = client.post(
        "/v1/attrition/predict",
        json={
            "employee_id": "EMP0002",
            "features": {}
        }
    )

    assert response.status_code == 422


def test_attrition_empty_employee_id():
    response = client.post(
        "/v1/attrition/predict",
        json={
            "employee_id": "",
            "features": {}
        }
    )

    assert response.status_code == 422

# CHATBOT API TESTS - TASK 17

def test_chatbot_valid():
    response = client.post(
        "/v1/chatbot/chat",
        json={
            "message": "Hello, how can you help me?",
            "session_id": "pytest-session-01"
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert "intent" in data
    assert "confidence" in data
    assert "reply" in data
    assert "fallback" in data    

def test_chatbot_conversation_memory():
    session = "memory-test-01"

    client.post(
        "/v1/chatbot/chat",
        json={
            "message": "Hello, how can you help me?",
            "session_id": session
        }
    )

    response = client.post(
        "/v1/chatbot/chat",
        json={
            "message": "What did I ask you before?",
            "session_id": session
        }
    )

    assert response.status_code == 200
    assert response.json()["intent"] == "conversation_memory"