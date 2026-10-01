"""
Central configuration for the A3 control center.

Every path and name used by more than one module lives here so the
dataset, model, drift and monitoring code all agree on them.
"""

import os
from pathlib import Path

# -----------------------------------------------------------------------------
# Paths (resolved from this file so Docker and local runs behave the same)
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[1]
WORKSPACE = Path(os.getenv("WORKSPACE_DIR", BASE_DIR / "workspace"))
RAW_DIR = WORKSPACE / "raw"
A1_DIR = WORKSPACE / "a1"
DATASETS_DIR = WORKSPACE / "datasets"
REPORTS_DIR = WORKSPACE / "reports"
STATE_PATH = WORKSPACE / "state.json"

RAW_CSV = Path(os.getenv("RAW_CSV", RAW_DIR / "medicine_dataset.csv"))
A1_BUNDLE = Path(os.getenv("A1_BUNDLE", A1_DIR / "model.pkl"))

# -----------------------------------------------------------------------------
# External services
# -----------------------------------------------------------------------------
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_BROWSER_URL = os.getenv("MLFLOW_BROWSER_URL", "http://localhost:5000")
GRAFANA_BROWSER_URL = os.getenv("GRAFANA_BROWSER_URL", "http://localhost:3000")
PROMETHEUS_BROWSER_URL = os.getenv("PROMETHEUS_BROWSER_URL", "http://localhost:9090")

# -----------------------------------------------------------------------------
# MLflow names
# -----------------------------------------------------------------------------
DATASET_EXPERIMENT = "therapeutic_datasets"
TRAINING_EXPERIMENT = "therapeutic_training"
EVALUATION_EXPERIMENT = "therapeutic_evaluation"
DRIFT_EXPERIMENT = "therapeutic_drift"
REGISTERED_MODEL = "therapeutic_class_clf"

# -----------------------------------------------------------------------------
# A1 constants (must match the A1 notebook exactly)
# -----------------------------------------------------------------------------
MIN_GENERICS = 10
RANDOM_STATE = 42
PROTECT = {
    "Vaccines, Anti-sera & Immunoglobulin": "Vaccines & Immunoglobulin",
    "Antacid with laxative action, Antacids": "Antacids",
}
GENERIC_TEXT_COLS = [
    "Indications", "Pharmacology", "Side Effects",
    "Precautions & Warnings", "Dosage & Administration",
]
BRAND_TEXT_COLS = ["Brand Name", "Company", "Dosage Form", "Strength"]

TFIDF_PARAMS = dict(
    ngram_range=(1, 2), min_df=3, max_df=0.85,
    max_features=50_000, sublinear_tf=True,
)
LOGREG_PARAMS = dict(
    C=3, max_iter=2000, class_weight="balanced",
    solver="liblinear", random_state=RANDOM_STATE,
)

# -----------------------------------------------------------------------------
# Dataset versions
# v1 reproduces A1. v2 simulates a new data source whose monographs only carry
# Indications + Dosage & Administration (covariate drift in the text).
# The train/val/test assignment of every generic is shared across versions.
# -----------------------------------------------------------------------------
DATASET_VERSIONS = {
    "v1": {
        "title": "A1 baseline: full monographs",
        "generic_cols": GENERIC_TEXT_COLS,
        "description": (
            "Reproduces the A1 dataset: single-label rows for classes with at "
            "least 10 generics, all five clinical text sections, lemmatized."
        ),
        "parent": None,
    },
    "v2": {
        "title": "Drifted feed: thin monographs",
        "generic_cols": ["Indications", "Dosage & Administration"],
        "description": (
            "Same generics, labels and splits as v1, but Pharmacology, Side "
            "Effects and Precautions & Warnings are missing, as if the data "
            "came from a leaner source. Documents are much shorter."
        ),
        "parent": "v1",
    },
}

PSI_THRESHOLD = float(os.getenv("PSI_THRESHOLD", "0.20"))
