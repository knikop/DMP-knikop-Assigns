# 420-976-VA ---- Data Mining Project
## LEA.EU --- Artificial Intelligence & Data Science --- Fall 2026

### Assignment Repository for Data Mining Project Class
- Consists of Full data pipeline using a dataset from Kaggle, then full deployment and dashboarding of said pipeline.

### [A1 — Full NLP Pipeline](./A1-Full-NLP-Pipeline)
Therapeutic Class classification from clinical drug text.
TF-IDF + Logistic Regression, 46 classes, 89.0% test accuracy against a 9.4% baseline.

### [A2 — Deployment](./A2)
Containerized deployment of the drug classifier using **FastAPI**, **Docker**, and **Uvicorn**. The service exposes an active endpoint on port 8080 with line-buffered pipeline logging for real-time monitoring and diagnostic testing.

---

#### **1. Building the Python API (FastAPI)**

The core application is built using **FastAPI** and served locally using **Uvicorn** on port 8080. 

##### **Development Execution**
To launch the development server locally, execute:
```bash
uvicorn main:app --host 127.0.0.1 --port 8080 --reload
```

##### **Core API Endpoints Tested**
*   **Health Check (`GET /health`)**
    Verifies API uptime, core dependencies, and ensures the machine learning model is successfully loaded into memory. Returns high-level metrics including model accuracy and macro F1 scores.
*   **Class Inventory (`GET /classes`)**
    Exposes the full catalog of predictable drug classification categories handled by the trained model (e.g., *4-Quinolone preparations, Adjunct anti-epileptic drugs, Antacids, Anti-emetic drugs*).
*   **Model Prediction (`POST /predict`)**
    Accepts a raw text payload containing drug monograph info or generic descriptions. The API automatically cleans the data via a preprocessing pipeline, computes model weights, and returns a JSON prediction category, confidence scores, and processing latency.

---

#### **2. Containerization & Troubleshooting (Docker)**

##### **The Networking Challenge**
When first migrating the working application into a Docker container, the service failed to load when accessed from the container environment, despite working perfectly on a direct native localhost setup. 

##### **Root Cause Analysis**
Changing the Uvicorn host flag to `--host 127.0.0.1` or `--host localhost` inside the Dockerfile `CMD` instruction breaks the service entirely. This occurs because Docker isolates the container's network namespace; binding to `127.0.0.1` inside a container restricts traffic strictly to internal container processes, making it inaccessible to the host machine. The server *must* bind to `--host 0.0.0.0` to listen on all interfaces. However, some local IDE environments (like VS Code) require a local loopback link reference to reliably map exposed port forwards.

##### **The Solution (Optimized Entrypoint)**
To preserve external routing while simultaneously providing a functional, clickable loopback link within the VS Code environment, the Dockerfile entrypoint wrapper was updated to pipe and transform output logs dynamically:

```dockerfile
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1 2>&1 | sed -u 's/0.0.0.0/127.0.0.1/g'"]
```
This forces the application to listen globally inside Docker (`0.0.0.0`) while streaming a cleanly rewritten `127.0.0.1` console link for local debugging convenience.

---

#### **3. Cloud Deployment (Google Cloud Run)**

The classifier is configured for automated cloud deployment via the Google Cloud SDK, pushing directly from local source to a fully managed container environment.

##### **Prerequisites & GCP Setup**
1. Download the **Google Cloud SDK** and extract it into your environment folder.
2. Initialize and authenticate the connection by running:
   ```powershell
   gcloud auth login
   gcloud config set project a2-drug-classifier
   gcloud services enable ://googleapis.com ://googleapis.com ://googleapis.com
   ```

##### **Deployment Command**
Deploy the application instance directly using Google Cloud Build and Cloud Run with the following resource allocations:
```powershell
gcloud run deploy drug-classifier `
 --source . ` 
 --region northamerica-northeast1 ` 
 --allow-unauthenticated ` 
 --memory 2Gi `
 --cpu 2 ` 
 --timeout 120 
```
* **Live Service URL:** `https://drug-classifier-872552059775.northamerica-northeast1.run.app`

---

#### **4. GCS Monitoring & Verification**

Once deployed, run a verification check to confirm that the live service responds and that the model state is healthy.

```powershell
# 1. Fetch the live service URL into a PowerShell variable 
\$URL = (gcloud run services describe drug-classifier --region northamerica-northeast1 --format='value(status.url)') 

# 2. Test the health endpoint 
curl "\$URL/health" 

# Alternative PowerShell native check:
Invoke-RestMethod "\$URL/health"
```

##### **Error & Stress Handling Diagnostics**
Features automated validation fallback mechanisms. Submitting empty text payloads or malformed JSON objects generates structural validation errors detailing missing properties (`text` or `generic_text` fields) to protect pipeline integrity.

##### **Status Metrics**
* **Deployment Status:** **Healthy** and actively listening.
* **Initialization:** The classification model successfully compiled, initialized, and loaded into Cloud Run's memory correctly.
* **Performance:** Reports a **test accuracy reading of 89%**, matching local evaluation expectations.

### [A3 — Dashboarding](/A3)

This project extends the A1 therapeutic class classifier (TF-IDF + Logistic Regression on drug monograph text) and the A2 FastAPI service into a monitored ML workflow:

- **Dataset versioning** in MLflow: `medicine_v1` (the A1 data) and `medicine_v2` (a drifted feed).
- **Model versioning** in the MLflow Model Registry: `therapeutic_class_clf` version 1 (the real A1 `model.pkl`) and version 2 (retrained on v2).
- **A control center** (FastAPI) with dataset and model version selectors, a prediction interface, metric charts and model comparison charts.
- **A Grafana dashboard** fed by Prometheus: dataset statistics, model performance, drift indicators and live serving metrics.

