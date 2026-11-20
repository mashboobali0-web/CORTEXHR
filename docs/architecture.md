flowchart TD
    A[HR Data Sources] --> B[Data Audit and Preprocessing]
    B --> C[Reusable Feature Engineering]

    C --> D[Attrition Prediction]
    C --> E[Attendance Anomaly Detection]
    C --> F[Payroll Anomaly Detection]
    C --> G[Pay-Band Prediction]

    H[Resume Data] --> I[Resume Screener]
    J[HR Questions] --> K[HR Chatbot]
    L[Workforce History] --> M[Headcount Forecasting]

    D --> N[FastAPI Backend]
    E --> N
    F --> N
    G --> N
    I --> N
    K --> N
    M --> N

    N --> O[Streamlit Insights Console]
    O --> P[HR User]

    Q[Monitoring and Fairness Audits] --> N
    Q --> R[Model Cards and Reports]