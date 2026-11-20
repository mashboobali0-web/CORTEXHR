import os
import json
import requests
import streamlit as st
import pandas as pd

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="CortexHR AI Insights Console",
    page_icon="🧠",
    layout="wide"
)

API_URL = os.getenv(
    "CORTEXHR_API_URL",
    "https://cortexhr-api-p3am.onrender.com"
).rstrip("/")

REVIEW_LABEL = "⚠️ AI-generated, for human review"


# ---------------------------------
# API FUNCTIONS
# ---------------------------------

def api_get(endpoint, params=None):
    try:
        response = requests.get(
            f"{API_URL}{endpoint}",
            params=params,
            timeout=90
        )
        response.raise_for_status()
        return response.json()

    except requests.exceptions.Timeout:
        st.error("The API took too long to respond. Please try again.")

    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to CortexHR API. Check the API URL.")

    except requests.exceptions.HTTPError as e:
        st.error(f"API request failed: {e}")

    except Exception as e:
        st.error(f"Unexpected error: {e}")

    return None


def api_post(endpoint, payload):
    try:
        response = requests.post(
            f"{API_URL}{endpoint}",
            json=payload,
            timeout=90
        )
        response.raise_for_status()
        return response.json()

    except requests.exceptions.Timeout:
        st.error("The API took too long to respond.")

    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to CortexHR API.")

    except requests.exceptions.HTTPError as e:
        st.error(f"API error: {e}")

    except Exception as e:
        st.error(f"Unexpected error: {e}")

    return None


def show_result(result):
    if result is not None:
        st.success("Analysis completed successfully!")
        st.warning(REVIEW_LABEL)
        st.json(result)


# ---------------------------------
# HEADER
# ---------------------------------

st.title("🧠 CortexHR AI Insights Console")

st.markdown(
    "### Intelligent Human Resource Management System"
)

st.caption(
    "Attrition Prediction | Anomaly Detection | "
    "HR Assistant | Resume Screening | Workforce Forecasting"
)

st.divider()


# ---------------------------------
# API STATUS
# ---------------------------------

with st.sidebar:

    st.title("CortexHR")

    st.write("API Connection")

    if st.button("Check API Health"):

        health = api_get("/v1/health")

        if health is not None:
            st.success("API is online")
            st.json(health)

    st.divider()

    st.info(
        "AI predictions are decision-support tools. "
        "All results require human review."
    )


# ---------------------------------
# FIVE FEATURE TABS
# ---------------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Attrition Risks",
    "🚨 Anomalies",
    "🤖 HR Assistant",
    "📄 Resume Screener",
    "📈 Forecast"
])


# =================================
# TAB 1: ATTRITION RISKS
# =================================

with tab1:

    st.header("Employee Attrition Prediction")

    st.write(
        "Estimate employee attrition risk using the trained model."
    )

    employee_id = st.text_input(
        "Employee ID",
        value="EMP001"
    )

    st.subheader("Employee Features")

    default_features = {
        "department_id": "DEPT001",
        "role_id": "ROLE001",
        "job_level": 2,
        "work_location": "Office",
        "work_mode": "Hybrid",
        "employment_type": "Full-time",
        "highest_education": "Bachelor",
        "tenure_months": 24,
        "total_experience_years": 3,
        "previous_employers_count": 1,
        "commute_distance_km": 10,
        "annual_fixed_pay": 500000,
        "comp_ratio": 1.0,
        "raises_received": 1,
        "last_raise_pct": 5.0,
        "months_since_last_raise": 12,
        "promotions_received": 0,
        "months_since_last_promotion": 24,
        "internal_transfers": 0,
        "last_performance_rating": 3,
        "last_engagement_score": 3,
        "manager_changes_12m": 0,
        "training_hours_12m": 20,
        "attendance_rate_3m": 0.95,
        "late_arrivals_3m": 2,
        "avg_overtime_hours_per_month_3m": 5,
        "avg_hours_worked_3m": 160,
        "wfh_share_3m": 0.5,
        "unpaid_leave_days_6m": 0,
        "paid_leave_days_6m": 5,
        "dept_attrition_rate_prior_12m": 0.1
    }

    features_text = st.text_area(
        "Edit employee feature JSON",
        value=json.dumps(default_features, indent=4),
        height=400
    )

    if st.button("Predict Attrition", key="attrition"):

        try:

            features = json.loads(features_text)

            payload = {
                "employee_id": employee_id,
                "features": features
            }

            result = api_post(
                "/v1/attrition/predict",
                payload
            )

            show_result(result)

        except json.JSONDecodeError:
            st.error("Invalid JSON. Please correct the feature data.")


# =================================
# TAB 2: ANOMALIES
# =================================

with tab2:

    st.header("Attendance & Payroll Anomaly Detection")

    attendance_tab, payroll_tab = st.tabs([
        "Attendance",
        "Payroll"
    ])

    # ATTENDANCE

    with attendance_tab:

        st.subheader("Attendance Anomaly Detection")

        employee_id = st.text_input(
            "Attendance Employee ID",
            "EMP001"
        )

        scheduled_days = st.number_input(
            "Scheduled Days", min_value=0, value=22
        )

        present_days = st.number_input(
            "Present Days", min_value=0, value=20
        )

        wfh_days = st.number_input(
            "WFH Days", min_value=0, value=5
        )

        paid_leave_days = st.number_input(
            "Paid Leave Days", min_value=0, value=1
        )

        unpaid_absence_days = st.number_input(
            "Unpaid Absence Days", min_value=0, value=1
        )

        late_arrivals = st.number_input(
            "Late Arrivals", min_value=0, value=2
        )

        attendance_rate = st.number_input(
            "Attendance Rate",
            min_value=0.0,
            max_value=1.0,
            value=0.90
        )

        if st.button("Check Attendance"):

            payload = {
                "employee_id": employee_id,
                "scheduled_days": scheduled_days,
                "present_days": present_days,
                "wfh_days": wfh_days,
                "paid_leave_days": paid_leave_days,
                "unpaid_absence_days": unpaid_absence_days,
                "late_arrivals": late_arrivals,
                "attendance_rate": attendance_rate
            }

            result = api_post(
                "/v1/anomaly/attendance",
                payload
            )

            show_result(result)

    # PAYROLL

    with payroll_tab:

        st.subheader("Payroll Anomaly Detection")

        employee_id = st.text_input(
            "Payroll Employee ID",
            "EMP002"
        )

        gross_pay = st.number_input(
            "Gross Pay", min_value=0.0, value=50000.0
        )

        deductions = st.number_input(
            "Total Deductions", min_value=0.0, value=5000.0
        )

        net_pay = st.number_input(
            "Net Pay", min_value=0.0, value=45000.0
        )

        if st.button("Check Payroll"):

            payload = {
                "employee_id": employee_id,
                "gross_pay": gross_pay,
                "total_deductions": deductions,
                "net_pay": net_pay
            }

            result = api_post(
                "/v1/anomaly/payroll",
                payload
            )

            show_result(result)


# =================================
# TAB 3: HR ASSISTANT
# =================================

with tab3:

    st.header("🤖 CortexHR Assistant")

    st.write(
        "Ask questions about HR policies and employee management."
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "session_id" not in st.session_state:
        st.session_state.session_id = "cortexhr-console"

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):
            st.write(message["content"])

    user_message = st.chat_input(
        "Ask your HR question..."
    )

    if user_message:

        st.session_state.chat_history.append({
            "role": "user",
            "content": user_message
        })

        with st.chat_message("user"):
            st.write(user_message)

        payload = {
            "message": user_message,
            "session_id": st.session_state.session_id
        }

        result = api_post(
            "/v1/chatbot/chat",
            payload
        )

        if result is not None:

            reply = result.get(
                "reply",
                "No response received."
            )

            with st.chat_message("assistant"):

                st.warning(REVIEW_LABEL)

                st.write(reply)

                if "confidence" in result:
                    st.caption(
                        f"Confidence: {result['confidence']}"
                    )

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": reply
            })

    if st.button("Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()


# =================================
# TAB 4: RESUME SCREENER
# =================================

with tab4:

    st.header("📄 Resume Ranking System")

    st.write(
        "Rank available resumes against a job description."
    )

    job_id = st.text_input(
        "Job ID",
        "JOB001"
    )

    top_k = st.slider(
        "Number of candidates",
        min_value=1,
        max_value=20,
        value=5
    )

    if st.button("Rank Resumes"):

        payload = {
            "job_id": job_id,
            "top_k": top_k
        }

        result = api_post(
            "/v1/resume/rank",
            payload
        )

        show_result(result)


# =================================
# TAB 5: WORKFORCE FORECAST
# =================================

with tab5:

    st.header("📈 Workforce Forecast")

    st.write(
        "Forecast future workforce headcount."
    )

    department_id = st.text_input(
        "Department ID (ALL for all departments)",
        "ALL"
    )

    metric = st.selectbox(
        "Forecast Metric",
        [
            "headcount_end",
            "exits",
            "hires"
        ]
    )

    if st.button("Generate Forecast"):

        result = api_get(
            "/v1/forecast/predict",
            params={
                "department_id": department_id,
                "metric": metric
            }
        )

        if result is not None:

            st.warning(REVIEW_LABEL)

            if isinstance(result, list):

                df = pd.DataFrame(result)

                st.dataframe(
                    df,
                    use_container_width=True
                )

                if "forecast_value" in df.columns:

                    st.line_chart(
                        df.set_index("forecast_month")[
                            "forecast_value"
                        ]
                    )

            else:
                st.json(result)


# ---------------------------------
# FOOTER
# ---------------------------------

st.divider()

st.caption(
    "CortexHR AI | Human-reviewed AI decision support | Task 19"
)