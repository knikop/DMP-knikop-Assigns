"""
A2 - Therapeutic Class Prediction API

Serves the LogisticRegression + TF-IDF bundle trained in A1. 
The bundle is expected to be a dictionary matching the schema:
{"model", "vectorizer", "label_encoder", "meta"}.

This module initializes a FastAPI application, loads the trained model artifacts
during startup, exposes inference endpoints, and mounts a static frontend.
"""

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import joblib
import numpy as np
from pydantic import BaseModel, Field

# Internal ML pipeline imports
from preprocessing import build_text, warm_up

# -----------------------------------------------------------------------------
# Logging and Configuration
# -----------------------------------------------------------------------------

# Logs go to stdout, which is natively collected by Cloud Run's Logs Explorer.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("a2")

# Environment variables
MODEL_PATH = os.getenv("MODEL_PATH", "models/model.pkl")

# Global Application State Variables
BUNDLE: Optional[Dict[str, Any]] = None
LOAD_ERROR: Optional[str] = None

# -----------------------------------------------------------------------------
# Lifespan and Application Initialization
# -----------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(_: FastAPI):
    """
    Manages the FastAPI application lifecycle.
    
    Loads the serialized model bundle into memory and warms up the spaCy 
    preprocessing pipeline during startup to prevent cold-start latency 
    on the initial user requests.
    """
    global BUNDLE, LOAD_ERROR
    t0 = time.time()

    # Load ML Model Components
    try:
        BUNDLE = joblib.load(MODEL_PATH)

        # Guard clause: Fail fast if the saved bundle is corrupted or incomplete
        for key in ("model", "vectorizer", "label_encoder"):
            if key not in BUNDLE:
                raise KeyError(f"model.pkl is missing the required '{key}' key")

        log.info(
            "Model loaded in %.2fs | %d classes | %d TF-IDF features",
            time.time() - t0,
            len(BUNDLE["label_encoder"].classes_),
            len(BUNDLE["vectorizer"].vocabulary_),
        )
    except Exception as exc:
        LOAD_ERROR = str(exc)
        log.error("Model failed to load from %s: %s", MODEL_PATH, exc)

    # Warm up Preprocessing Pipeline
    try:
        warm_up()
        log.info("spaCy pipeline warm after %.2fs total", time.time() - t0)
    except Exception as exc:
        log.error("spaCy warm-up failed: %s", exc)

    yield

app = FastAPI(
    title="Therapeutic Class Classifier",
    description="Predicts a drug's therapeutic class from its monograph text.",
    version="1.0.0",
    lifespan=lifespan,
)

# Cross-Origin Resource Sharing (CORS) Middleware
# Required if the UI frontend communicates from a separate host or port
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------------------------------------------------------
# Data Models (Schemas)
# -----------------------------------------------------------------------------

# Define a class for user inputs based upon preprocessing.py
class PredictionInput(BaseModel):
    """
    Pydantic schema representing the raw data payload.
    """
    text: Optional[str] = Field(
            None, description="Raw drug monograph text. Alias for generic_text."
        )
    generic_text: Optional[str] = Field(
        None,
        description="Clinical text details: Indications, pharmacology, side effects, warnings, dosage.",
    )
    brand_text: Optional[str] = Field(
        "", description="Contextual metadata: brand name, company, dosage form, strength."
    )
    top_k: int = Field(3, ge=1, le=10, description="Number of ranked classification results to return.")

# -----------------------------------------------------------------------------
# API Route Endpoints
# -----------------------------------------------------------------------------
   
@app.get("/health")
def health() -> Dict[str, Any]:
    """
    Liveness and readiness probe checking model availability and evaluation metrics.
    
    Returns:
        dict: High-level health status alongside training evaluation metrics.
    """
    if BUNDLE is None:
        return {"status": "unhealthy", "model_loaded": False, "error": LOAD_ERROR}
    meta = BUNDLE.get("meta", {})
    return {
        "status": "ok",
        "model_loaded": True,
        "n_classes": len(BUNDLE["label_encoder"].classes_),
        "test_accuracy": meta.get("test_accuracy"),
        "test_macro_f1": meta.get("test_macro_f1"),
    }

@app.get("/classes")
def classes() -> Dict[str, Any]:
    """
    Retrieves the complete catalog of valid therapeutic target classes.
    
    Returns:
        dict: Alphabetically sorted list of all supported target labels.
    """
    if BUNDLE is None:
        return {"error": "Model is not loaded."}
    return {"classes": sorted(BUNDLE["label_encoder"].classes_.tolist())}

@app.post("/predict")
def predict(data: PredictionInput) -> Dict[str,Any]:
    """
    Classifies a drug monograph payload into its most likely therapeutic target classes.
    
    Args:
        data (PredictionInput): Validated request payload containing the text properties.

    Returns:
        dict: Top target class prediction, probability scoring, and ranked alternatives.
    """
    if BUNDLE is None:
      return {"error": f"Model is not loaded. {LOAD_ERROR or ''}".strip()}

    # Extract clinical text prioritizing 'generic_text', fallback to 'text'
    generic = data.generic_text or data.text
    if not generic or not generic.strip():
        return {"error": "Provide monograph text in 'text' or 'generic_text'."}
      
    t0 = time.time()
    try:
        # Preprocessing preserves exact transformation from A1 training to prevent skew
        processed = build_text(generic, data.brand_text or "")
      
        if not processed:
            return {
                "Nothing usable left after cleaning. "
                "The text may be too short or contain no English words."
            }

        # Pipeline transformation: Vectorizer -> Classifier Model
        # Bundle needs three-step path -> Vectorizer, then model, then label_encoder
        x = BUNDLE["vectorizer"].transform([processed])
        proba = BUNDLE["model"].predict_proba(x)[0]
        labels = BUNDLE["label_encoder"].classes_

        # Sort indices in descending probability order and slice top_k
        order = np.argsort(proba)[::-1][: data.top_k]
        ranked = [
            {"label": str(labels[i]), "probability": round(float(proba[i]), 4)}
            for i in order
        ]

        elapsed = round((time.time() - t0) * 1000, 1)
        log.info(
            "predict ok | %d chars in | top=%s p=%.3f | %sms",
            len(generic),
            ranked[0]["label"],
            ranked[0]["probability"],
            elapsed,
        )

        return {
            "prediction": ranked[0]["label"],
            "confidence": ranked[0]["probability"],
            "top_k": ranked,
            "processed_preview": processed[:200],
            "latency_ms": elapsed
        }

    except Exception as exc:
        log.exception("Prediction failed")
        return {"error": f"Prediction failed: {exc}"}

# -----------------------------------------------------------------------------
# Static Web Frontend UI Mounting
# -----------------------------------------------------------------------------

# Mounted last to ensure it does not shadow dynamic API endpoint routing paths.
STATIC_DIR = Path(__file__).parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    def home() -> FileResponse:
        """
        Serves the single-page application dashboard home interface.
        """
        return FileResponse(STATIC_DIR / "index.html")