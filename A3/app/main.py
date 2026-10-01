"""
A3 control center - FastAPI entry point.

Routes (all JSON unless noted):
  GET  /                               web UI (app/static/index.html)
  GET  /metrics                        Prometheus scrape endpoint
  GET  /api/state                      datasets, models, evaluations, drift, jobs, links
  POST /api/datasets/{version}/build   background job: build + log dataset v1 / v2
  GET  /api/datasets/{version}/examples  raw test examples for the prediction form
  POST /api/models/import-a1           background job: register A1 model.pkl
  POST /api/models/train               background job: train on a dataset version
  POST /api/models/evaluate            background job: cross-evaluate every model
  POST /api/drift/evaluate             background job: drift between two versions
  POST /api/pipeline/run-all           background job: everything above, in order
  GET  /api/jobs/{id}                  job status + log
  POST /api/predict                    predict with a chosen model version
  GET  /report                         latest drift report (HTML)
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from app import config, monitoring
from app.datasets import build_dataset_version, load_examples
from app.drift import evaluate_drift
from app.models import (evaluate_all, import_a1_model, model_version_or_champion,
                        predict as model_predict, train_model)
from app.preprocessing import warm_up
from app.state import JOBS, ensure_dirs, list_jobs, read_state, start_job

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("a3")
STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_dirs()
    monitoring.sync_from_state()  # rebuild gauges after a restart
    try:
        warm_up()
        log.info("spaCy pipeline warm")
    except Exception as exc:
        log.error("spaCy warm-up failed: %s", exc)
    yield


app = FastAPI(title="A3 Therapeutic Class Control Center", version="3.0.0", lifespan=lifespan)


# -----------------------------------------------------------------------------
# Schemas
# -----------------------------------------------------------------------------
class TrainRequest(BaseModel):
    dataset_version: str = Field("v2", description="Dataset version to train on")


class DriftRequest(BaseModel):
    reference: str = "v1"
    current: str = "v2"


class RunAllRequest(BaseModel):
    force: bool = Field(False, description="Rebuild/retrain even if versions already exist")


class PredictRequest(BaseModel):
    model_version: Optional[str] = Field(None, description="Registry version; defaults to the champion")
    text: str = Field(..., min_length=1, description="Clinical monograph text")
    brand_text: str = ""
    top_k: int = Field(3, ge=1, le=10)


# -----------------------------------------------------------------------------
# Pages and metrics
# -----------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    monitoring.sync_if_changed()
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/report", response_class=HTMLResponse)
def report() -> HTMLResponse:
    path = config.REPORTS_DIR / "latest.html"
    if not path.exists():
        raise HTTPException(404, "Run a drift evaluation first.")
    return HTMLResponse(path.read_text(encoding="utf-8"))


# -----------------------------------------------------------------------------
# State and jobs
# -----------------------------------------------------------------------------
@app.get("/api/state")
def state() -> Dict[str, Any]:
    s = read_state()
    for m in s["datasets"].values():
        m.pop("class_share", None)  # keep the payload small; Grafana has it
    return {
        **s,
        "available_versions": {k: v["title"] for k, v in config.DATASET_VERSIONS.items()},
        "inputs": {"raw_csv": config.RAW_CSV.exists(), "a1_bundle": config.A1_BUNDLE.exists()},
        "registered_model": config.REGISTERED_MODEL,
        "links": {"mlflow": config.MLFLOW_BROWSER_URL, "grafana": config.GRAFANA_BROWSER_URL,
                  "prometheus": config.PROMETHEUS_BROWSER_URL},
        "jobs": list_jobs(5),
    }


@app.get("/api/jobs/{job_id}")
def job(job_id: str) -> Dict[str, Any]:
    if job_id not in JOBS:
        raise HTTPException(404, "Unknown job")
    return JOBS[job_id]


def _check_version(version: str) -> None:
    if version not in config.DATASET_VERSIONS:
        raise HTTPException(400, f"Unknown dataset version '{version}'. Use one of {list(config.DATASET_VERSIONS)}.")


# -----------------------------------------------------------------------------
# Workflow endpoints (each starts a background job)
# -----------------------------------------------------------------------------
@app.post("/api/datasets/{version}/build")
def build_dataset(version: str) -> Dict[str, Any]:
    _check_version(version)
    return start_job(f"build dataset {version}", lambda log: build_dataset_version(version, log))


@app.get("/api/datasets/{version}/examples")
def dataset_examples(version: str) -> Dict[str, Any]:
    _check_version(version)
    try:
        return {"version": version, "examples": load_examples(version)}
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/models/import-a1")
def import_a1() -> Dict[str, Any]:
    if "v1" not in read_state()["datasets"]:
        raise HTTPException(400, "Build dataset v1 first: the A1 model is evaluated on it.")
    return start_job("register A1 model", import_a1_model)


@app.post("/api/models/train")
def train(req: TrainRequest) -> Dict[str, Any]:
    _check_version(req.dataset_version)
    if req.dataset_version not in read_state()["datasets"]:
        raise HTTPException(400, f"Build dataset {req.dataset_version} first.")
    return start_job(f"train on {req.dataset_version}", lambda log: train_model(req.dataset_version, log))


@app.post("/api/models/evaluate")
def evaluate() -> Dict[str, Any]:
    return start_job("cross-evaluate models", evaluate_all)


@app.post("/api/drift/evaluate")
def drift(req: DriftRequest) -> Dict[str, Any]:
    _check_version(req.reference)
    _check_version(req.current)
    have = read_state()["datasets"]
    for v in (req.reference, req.current):
        if v not in have:
            raise HTTPException(400, f"Build dataset {v} first.")
    return start_job(f"drift {req.reference} -> {req.current}",
                     lambda log: evaluate_drift(req.reference, req.current, log))


@app.post("/api/pipeline/run-all")
def run_all(req: RunAllRequest = RunAllRequest()) -> Dict[str, Any]:
    def pipeline(log):
        s = read_state()
        for v in ("v1", "v2"):
            if req.force or v not in s["datasets"]:
                build_dataset_version(v, log)
            else:
                log(f"Dataset {v} already built, skipping")
        s = read_state()
        trained_on = {m["dataset_version"] for m in s["models"].values()}
        if req.force or "v1" not in trained_on:
            if config.A1_BUNDLE.exists():
                import_a1_model(log)
            else:
                log("No A1 bundle in workspace/a1/: retraining the A1 recipe on v1 instead")
                train_model("v1", log)
        if req.force or "v2" not in trained_on:
            train_model("v2", log)
        evaluate_all(log)
        evaluate_drift("v1", "v2", log)
        return {"message": "Pipeline complete"}
    return start_job("run full pipeline", pipeline)


# -----------------------------------------------------------------------------
# Prediction
# -----------------------------------------------------------------------------
@app.post("/api/predict")
def predict(req: PredictRequest) -> Dict[str, Any]:
    try:
        version = model_version_or_champion(req.model_version)
    except RuntimeError as exc:
        raise HTTPException(400, str(exc)) from exc
    try:
        with monitoring.LATENCY.labels(version).time():
            result = model_predict(version, req.text, req.brand_text, req.top_k)
    except ValueError as exc:
        monitoring.PREDICTIONS.labels(version, "rejected").inc()
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        monitoring.PREDICTIONS.labels(version, "error").inc()
        log.exception("Prediction failed")
        raise HTTPException(500, f"Prediction failed: {exc}") from exc
    monitoring.PREDICTIONS.labels(version, "success").inc()
    monitoring.PREDICTED_CLASS.labels(version, result["prediction"]).inc()
    monitoring.CONFIDENCE.labels(version).observe(result["confidence"])
    log.info("predict v%s | %s p=%.3f | %sms", version, result["prediction"],
             result["confidence"], result["latency_ms"])
    return result


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
