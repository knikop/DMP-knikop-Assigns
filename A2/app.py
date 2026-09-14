"""
A2 - Therapeutic Class prediction API

Serves the LogisticRegression + TF-IDF bundle trained in A1.
The bundle is a dict: {"model", "vectorizer", "label_encoder", "meta"}.
"""

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Import preprocessing pipeline
from preprocessing import build_text, warm_up

# Logs go to stdout, which is what Cloud Run's Logs Explorer reads.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("a2")

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.pkl")

BUNDLE = None
LOAD_ERROR = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load the model and warm spaCy once, so the first request isn't slow."""
    global BUNDLE, LOAD_ERROR
    t0 = time.time()
    try:
        BUNDLE = joblib.load(MODEL_PATH)

        # Raise an explicit error if the estimator lacks a vectorizer, 
        # rather than silently outputting poor predictions
        for key in ("model", "vectorizer", "label_encoder"):
            if key not in BUNDLE:
                raise KeyError(f"model.pkl is missing the '{key}' key")

        log.info(
            "Model loaded in %.2fs | %d classes | %d TF-IDF features",
            time.time() - t0,
            len(BUNDLE["label_encoder"].classes_),
            len(BUNDLE["vectorizer"].vocabulary_),
        )
    except Exception as exc:
        LOAD_ERROR = str(exc)
        log.error("Model failed to load from %s: %s", MODEL_PATH, exc)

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

# Allows the page to call the API if UI needs to be hosted seperately
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define an input class based on preprocessing
class PredictionInput(BaseModel):
    text: Optional[str] = Field(
            None, description="Monograph text. Alias for generic_text."
        )
    generic_text: Optional[str] = Field(
        None,
        description="Indications, pharmacology, side effects, warnings, dosage.",
    )
    brand_text: Optional[str] = Field(
        "", description="Brand name, company, dosage form, strength."
    )
    top_k: int = Field(3, ge=1, le=10, description="How many ranked classes to return.")
    
@app.get("/health")
def health():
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
def classes():
    if BUNDLE is None:
        return {"error": "Model is not loaded."}
    return {"classes": sorted(BUNDLE["label_encoder"].classes_.tolist())}

@app.post("/predict")
def predict(data: PredictionInput):
    if BUNDLE is None:
      return {"error": f"Model is not loaded. {LOAD_ERROR or ''}".strip()}
      
    generic = data.generic_text or data.text
    if not generic or not generic.strip():
        return {"error": "Provide monograph text in 'text' or 'generic_text'."}
      
    t0 = time.time()
    try:
        # Exactly the same transformation used in A1 training — no train/serve skew.
        processed = build_text(generic, data.brand_text or "")
      
        if not processed:
            return {
                "error": "Nothing usable left after cleaning. "
                "The text may be too short or contain no English words."
            }
        
        # Bundle needs three-step path
        # Vectorizer, then model, then label_encoder
        x = BUNDLE["vectorizer"].transform([processed])
        proba = BUNDLE["model"].predict_proba(x)[0]
        labels = BUNDLE["label_encoder"].classes_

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