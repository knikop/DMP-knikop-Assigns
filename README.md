# 420-976-VA ---- Data Mining Project
## LEA.EU --- Artificial Intelligence & Data Science --- Fall 2026

### Assignment Repository for Data Mining Project Class
- Consists of Full data pipeline using a dataset from Kaggle, then full deployment and dashboarding of said pipeline.

### [A1 — Full NLP Pipeline](./A1-Full-NLP-Pipeline)
Therapeutic Class classification from clinical drug text.
TF-IDF + Logistic Regression, 46 classes, 89.0% test accuracy against a 9.4% baseline.

### [A2 — Deployment](./A2)
Containerized deployment of the drug classifier using FastAPI, Docker, and Uvicorn. Exposes an active local endpoint (`/predict`, `/classes` and `/health`) on port 8080 with line-buffered pipeline logging.
*Work in Progress.*

### A3 — Dashboarding
*Planned.*