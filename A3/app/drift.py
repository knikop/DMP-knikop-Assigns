"""
Step 3 - Drift indicators for text data.

PSI / KS / JS need numbers, and inputs are documents, so drift is measured
on four signals derived from the text (reference test split vs current test split):

  n_tokens     document length after lemmatization     -> covariate drift
  oov_rate     share of tokens outside the reference     -> vocabulary drift
               model's TF-IDF vocabulary (ignored by it)
  confidence   max predicted probability of the         -> prediction drift
               reference model on each document
  label        class distribution (categorical PSI/JS)   -> label / prior drift

A PSI above PSI_THRESHOLD (0.20 by default) on any signal is a breach.
Rule of thumb: PSI < 0.10 stable, 0.10-0.20 moderate, > 0.20 significant.
"""

import html
import json
from typing import Any, Callable, Dict, Optional, Tuple

import mlflow
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp

from app import config
from app.datasets import load_dataset, mlflow_dataset
from app.models import get_model
from app.state import now, read_state, update_state

Log = Callable[[str], None]
EPS = 1e-6


def _binned(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # near-constant reference: fall back to equal-width bins
        lo, hi = min(reference.min(), current.min()), max(reference.max(), current.max())
        edges = np.linspace(lo, hi + EPS, bins + 1)
    edges[0], edges[-1] = -np.inf, np.inf
    expected = np.histogram(reference, bins=edges)[0] / len(reference)
    actual = np.histogram(current, bins=edges)[0] / len(current)
    return np.clip(expected, EPS, None), np.clip(actual, EPS, None)


def psi_from_probs(expected: np.ndarray, actual: np.ndarray) -> float:
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def numeric_drift(reference: np.ndarray, current: np.ndarray) -> Dict[str, float]:
    expected, actual = _binned(reference, current)
    ks, p = ks_2samp(reference, current)
    return {
        "psi": psi_from_probs(expected, actual),
        "ks": float(ks),
        "ks_pvalue": float(p),
        "js": float(jensenshannon(expected, actual, base=2) ** 2),
        "reference_mean": float(np.mean(reference)),
        "current_mean": float(np.mean(current)),
    }


def categorical_drift(reference: pd.Series, current: pd.Series) -> Dict[str, float]:
    cats = sorted(set(reference) | set(current))
    e = reference.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    a = current.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    e, a = np.clip(e, EPS, None), np.clip(a, EPS, None)
    return {
        "psi": psi_from_probs(e, a),
        "ks": 0.0,  # KS is not defined for categories
        "ks_pvalue": 1.0,
        "js": float(jensenshannon(e, a, base=2) ** 2),
        "reference_mean": float(len(set(reference))),
        "current_mean": float(len(set(current))),
    }


def _reference_model_version(reference: str) -> Optional[str]:
    """Prefer a model trained on the reference data (the one in 'production' before drift)."""
    models = read_state()["models"]
    trained_on_ref = [v for v, m in models.items() if m["dataset_version"] == reference]
    if trained_on_ref:
        return min(trained_on_ref, key=int)
    return min(models, key=int) if models else None

