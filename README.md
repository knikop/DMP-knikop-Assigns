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

It versions the data and the models in MLflow, simulates data drift, measures the drift, and shows everything in a control center and a Grafana dashboard.

The following diagram shows how data moves between each service:
```mermaid
flowchart LR
    CSV[Raw CSV + A1 model.pkl] --> CC[Control center<br/>FastAPI]
    CC -- datasets, runs, models --> ML[MLflow<br/>tracking + registry]
    ML -- loads model version --> CC
    CC -- /metrics --> PR[Prometheus]
    PR --> GR[Grafana dashboard]
    U[You in the browser] --> CC
```
*** The control center dos the work and records everything in MLflow, then exposes numbers that Prometheus collects, then Grafana displays. ***

Before starting, copy two files from A1/A2 into `workspace/`. Both are git-ignored, so they are not in the repo:
- `workspace/raw/medicine_dataset.csv`: the raw Kaggle CSV
- `workspace/a1/model.pkl`: the A1 model bundle

The whole system runs with one command, `docker compose up --build`(logs open within terminal). Use `docker compose up --build -d`(logs will run in the background and terminal remains free)
It starts four services:

| Service | Role |
| --- | --- |
| Control center (FastAPI) | Builds dataset versions, registers and evaluates models, measures drift, serves predictions and a web UI |
| MLflow | Tracks dataset versions, training runs and evaluations, and stores the model registry |
| Prometheus | Scrapes metrics from the control center every 5 seconds |
| Grafana | Displays dataset statistics, model performance, drift indicators and live serving metrics |

| Service | URL | Login |
| --- | --- | --- |
| Control center | http://localhost:8000 | none |
| API docs | http://localhost:8000/docs | none |
| MLflow | http://localhost:5000 | none |
| Prometheus | http://localhost:9090 | none |
| Grafana | http://localhost:3000 | admin / admin |


## Workflow and where it is logged

| Step | Endpoint | MLflow |
| --- | --- | --- |
| Build dataset v1 / v2 | `POST /api/datasets/{v1,v2}/build` | Experiment `therapeutic_datasets`: one run per version with `log_input` (name, digest, schema), params, stats, artifacts |
| Register the A1 model | `POST /api/models/import-a1` | Experiment `therapeutic_training` + registry version 1 |
| Train on v2 | `POST /api/models/train` | Experiment `therapeutic_training` + registry version 2 |
| Cross-evaluate | `POST /api/models/evaluate` | Experiment `therapeutic_evaluation`: `macro_f1_on_v1`, `macro_f1_on_v2`, ... per model; alias `champion` |
| Measure drift | `POST /api/drift/evaluate` | Experiment `therapeutic_drift`: PSI/KS/JS per signal + HTML report |
| Predict | `POST /api/predict` | Loads `models:/therapeutic_class_clf/<version>` |

### The drift scenario

Two dataset versions answer one question: what happens when production data arrives with less information than the training data?

- **medicine_v1** reproduces the A1 dataset exactly. Each row combines five monograph sections: Indications, Pharmacology, Side Effects, Precautions & Warnings, and Dosage & Administration.
- **medicine_v2** keeps the same rows, labels and train/validation/test split, but only Indications and Dosage & Administration remain. This simulates a leaner data source, and documents shrink from a median of 320 tokens to 137.

Because only the text changes, any change in model performance comes from the drift alone.
Version 1 of the registered model `therapeutic_class_clf` is the original A1 model, imported without retraining; it reproduces the A1 test results exactly. Version 2 uses the same recipe, retrained on v2. Every model is evaluated on every dataset's test split.

Each version is logged as its own MLflow run in `therapeutic_datasets`, with `mlflow.log_input` (name, content digest and schema), parameters, statistics and artifacts. The digests are `78497d79` for v1 and `35470f73` for v2. Rebuilding a version from the same CSV produces the same digest.

### Results

Test macro-F1, with accuracy in brackets:

| Model | Trained on | Tested on v1 | Tested on v2 |
| --- | --- | --- | --- |
| Version 1 (A1 model) | v1 | 0.750 (89.0%) | 0.673 (87.6%) |
| Version 2 | v2 | 0.704 (89.4%) | 0.615 (85.7%) |

Note on registry versions. The registry holds four versions. Versions 3 and 4 were registered when the full pipeline was re-run with {"force": true}. They reproduce versions 1 and 2 to three decimal places, which confirms the pipeline is deterministic. The champion alias stays on version 1.

Drift between the v1 and v2 test splits:

| Signal | PSI | Reference → current |
| --- | --- | --- |
| Document length | 3.299 | 324 → 159 tokens |
| Model confidence | 1.127 | 0.472 → 0.318 |
| Tokens outside the model vocabulary | 0.865 | 9.4% → 9.9% |
| Class distribution | 0.000 | unchanged |

Drift compares the v1 and v2 test splits on four signals derived from the text, using PSI, KS and Jensen-Shannon divergence. A PSI above 0.20 counts as a breach. The `champion` alias goes to the model with the best test macro-F1 on the newest dataset.

### Key findings

1. **Drift was detected clearly.** Document length crossed the 0.20 PSI threshold by a wide margin, and the dashboard flagged a breach.
2. **Confidence gave a label-free warning.** The A1 model lost only 1.4 points of accuracy on thin monographs, but its average confidence fell from 0.47 to 0.32. In production, that drop would be visible before any labels arrived.
3. **Retraining on the drifted data did not help.** The retrained model scored lower than the original even on v2 data (0.615 vs 0.673 macro-F1). With less text to learn from, its vocabulary shrank from 50,000 to 27,949 terms. The system therefore kept the original model as the `champion` in the registry.
4. **The real fix is upstream.** When drift comes from lost information rather than new patterns, retraining on the poorer data cannot recover it. The better response is to restore the missing monograph sections at the data source.

### Implementation notes
- The A1 bundle (a dict of vectorizer, classifier and label encoder) is wrapped in a scikit-learn Pipeline so MLflow can register it. Nothing is refit, so it reproduces the A1 test accuracy (0.8901) and macro-F1 (0.7505) exactly.
- MLflow runs with `--serve-artifacts`, so models are uploaded through the server into its volume rather than into the client container.
- Prometheus gauges are rebuilt from `workspace/state.json`, so the dashboard survives container restarts.
- `requirements.txt` pins the A2 versions (scikit-learn 1.6.1, numpy 2.1.3) so the A1 pickle loads, plus `sqlalchemy<2.1`, which MLflow 2.17.2 requires.

### Shutdown and Resetting

#### Shutdown
```powershell
# Shutdown app connection to port without wiping data
docker compose down
```

#### Resetting
```powershell
# Wipe MLflow, Prometheus, and Grafana data
docker compose down -v

# Remove the instances from project workspace
rm -r -f workspace/datasets, workspace/reports, workspace/state.json

# Alternative powershell command
Remove-Item -Recurse -Force workspace/datasets, workspace/reports, workspace/state.json
```

Registry version numbers restart at 1 only after `down -v`.
