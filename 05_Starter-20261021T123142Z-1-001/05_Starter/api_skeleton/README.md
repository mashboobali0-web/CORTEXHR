CortexHR – Unified HR Intelligence API

Project Overview

CortexHR is an AI-powered Human Resource Management API that integrates machine learning models and HR services into one versioned FastAPI application.

Deployment: Render
API Base URL: https://cortexhr-api-p3am.onrender.com
API Documentation: https://cortexhr-api-p3am.onrender.com/docs
API Version: v1

Features and API Endpoints

Method| Endpoint| Description
GET| "/v1/health"| API health check
POST| "/v1/anomaly/attendance"| Attendance anomaly detection
POST| "/v1/anomaly/payroll"| Payroll anomaly detection
POST| "/v1/attrition/predict"| Employee attrition prediction
POST| "/v1/chatbot/chat"| HR chatbot
POST| "/v1/payband/predict"| Pay-band prediction
POST| "/v1/resume/rank"| Resume ranking
GET| "/v1/forecast/predict"| Workforce forecasting

Technology Stack

- Python
- FastAPI
- Pydantic
- Scikit-learn
- LightGBM
- Statsmodels
- Pandas and NumPy
- Joblib
- Uvicorn
- Pytest
- Requests

Model Loading

The application loads its saved model artifacts during application startup so that models can be reused across API requests instead of being retrained for every request.

Testing

Local API tests:

pytest app/test_api.py -v

Live API smoke test:

python smoke_test.py

Latest Live Smoke Test Result

Test| Result
Health| PASS
Attendance anomaly| PASS
Payroll anomaly| PASS
Attrition prediction| PASS
Chatbot| PASS
Pay-band prediction| PASS
Resume ranking| PASS
Workforce forecast| PASS

Total: 8 passed, 0 failed.

Deployment

The application is deployed on Render and connected to the GitHub repository.

Live API:
https://cortexhr-api-p3am.onrender.com

Swagger documentation:
https://cortexhr-api-p3am.onrender.com/docs

Production Considerations

For higher traffic and approximately 100 concurrent requests:

- Use multiple application workers where the hosting plan supports them.
- Configure request timeouts and connection limits.
- Avoid repeatedly loading models for each request.
- Monitor memory and CPU usage.
- Consider background processing for computationally expensive operations.
- Add authentication, rate limiting and structured logging.
- Use a production database or shared session store instead of in-memory chatbot sessions when running multiple workers.

Security

- Do not commit API keys, passwords, or other secrets.
- Store deployment secrets in Render environment variables.
- Validate incoming requests using Pydantic schemas.
- Keep dependencies updated and pinned.

Hosting

The application is deployed on Render.

Hosting-plan limitations, pricing, memory allocation, sleep behaviour and build limits should be reviewed against the selected Render plan before production use.

Project Repository

GitHub: https://github.com/mashboobali0-web/CORTEXHR

Task 17 Outcome

The unified CortexHR API has been deployed to Render. All eight live smoke-test checks returned HTTP 200 in the latest test run.

Hosting Platform Comparison

The following platforms were considered for deploying the CortexHR FastAPI application.

Factor| Render| Railway| Fly.io
Starting price| Free; paid web services from $7/month| Free trial; Hobby from $5/month plus usage| Around $2.19/month for a 256 MB shared machine
Memory| Free: 512 MB; paid plans offer more| Free: 0.5 GB; Hobby allows higher limits| Configurable machine memory
Idle behaviour| Free services sleep after 15 minutes of inactivity| Usage-based billing; check service configuration| Machines can be stopped or kept running
Build| Git-connected deployments and build pipeline| Builds are free| Docker-based deployment
Deployment| GitHub integration| GitHub integration| CLI and configuration-based deployment

Selected Platform: Render

Render was selected because:

- It supports Python and FastAPI applications.
- It integrates with GitHub for automatic deployment.
- It provides a public HTTPS API URL.
- It provides Swagger documentation through FastAPI.
- The CortexHR API was successfully deployed and tested on Render.

Production Considerations

The free Render service has 512 MB RAM and spins down after 15 minutes without incoming traffic. Its first request after sleeping may take approximately one minute.

For a production HR application, a paid always-on service with sufficient memory is preferable.

Load Testing Results

A local load test was performed using Python's concurrent request execution.

Metric| Result
Concurrent requests| 100
Total requests| 100
Successful requests| 100
Failed requests| 0
HTTP status| 200
Total execution time| 0.882 seconds
Average response time| 0.269 seconds
Maximum response time| 0.401 seconds
Minimum response time| 0.103 seconds

Result: All 100 requests completed successfully against the local API ("http://127.0.0.1:8000").

Limitation: This test was performed locally. The same performance has not yet been verified on the Render deployment. Production performance may vary depending on server resources, network conditions and traffic.

Pricing and resource details checked: November 2026.

Official references:

- Render: https://render.com/pricing
- Render free service limitations: https://render.com/docs/free
- Railway: https://docs.railway.com/pricing/plans
- Fly.io: https://fly.io/pricing/