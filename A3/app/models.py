"""
Step 2 - Model versioning with the MLflow Model Registry.

All versions live under ONE registered model, "therapeutic_class_clf", so the
registry shows Version 1, Version 2, ... side by side.

  import_a1_model()      -> registers your real A1 model.pkl (TF-IDF + LogReg,
                            C=3) as a sklearn Pipeline, evaluated on dataset v1.
  train_model(version)   -> trains the same A1 recipe on any dataset version.
  evaluate_all()         -> scores every model on every dataset's test split,
                            logs a comparison run per model, and moves the
                            "champion" alias to the best model on the newest data.
  predict()              -> loads models:/therapeutic_class_clf/<version>.

Why a Pipeline: mlflow.sklearn.log_model needs a sklearn estimator, and your A2
bundle is a dict. TfidfVectorizer + LogisticRegression in a Pipeline trained on
string labels removes the need for a separate LabelEncoder.
"""

import time
from typing import Any, Callable, Dict, List, Optional

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline

from app import config
from app.datasets import load_dataset, mlflow_dataset
from app.preprocessing import build_text
from app.state import now, read_state, update_state

Log = Callable[[str], None]
_MODEL_CACHE: Dict[str, Pipeline] = {}


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(**config.TFIDF_PARAMS)),
        ("clf", LogisticRegression(**config.LOGREG_PARAMS)),
    ])


def score(pipe: Pipeline, frame: pd.DataFrame) -> Dict[str, float]:
    y_true = frame["label"].to_numpy()
    proba = pipe.predict_proba(frame["clean_text"])
    y_pred = pipe.classes_[proba.argmax(axis=1)]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "mean_confidence": float(proba.max(axis=1).mean()),
        "n": int(len(frame)),
    }


def a1_bundle_to_pipeline(bundle: Dict[str, Any]) -> Pipeline:
    """
    Wrap the already-fitted A1 vectorizer + classifier in a Pipeline.
    The classifier was trained on LabelEncoder integers 0..n-1, in the same
    order as label_encoder.classes_, so swapping classes_ for the string
    labels makes predict() return class names directly. No refitting happens.
    """
    for key in ("model", "vectorizer", "label_encoder"):
        if key not in bundle:
            raise KeyError(f"A1 bundle is missing '{key}'")
    clf = bundle["model"]
    le = bundle["label_encoder"]
    if not np.array_equal(clf.classes_, np.arange(len(le.classes_))):
        raise ValueError("A1 classifier classes do not line up with the label encoder")
    clf.classes_ = np.asarray(le.classes_)
    return Pipeline([("tfidf", bundle["vectorizer"]), ("clf", clf)])


def _registry_version_for_run(run_id: str) -> str:
    client = MlflowClient(tracking_uri=config.MLFLOW_URI)
    for mv in client.search_model_versions(f"name='{config.REGISTERED_MODEL}'"):
        if mv.run_id == run_id:
            return str(mv.version)
    raise RuntimeError("Registered model version not found for run " + run_id)


# -----------------------------------------------------------------------------
# Register a model version (shared by A1 import and training)
# -----------------------------------------------------------------------------
