"""
Step 2 - Model versioning with the MLflow Model Registry.

All versions live under ONE registered model, "therapeutic_class_clf", so the
registry shows Version 1, Version 2, ... side by side.

  import_a1_model()      -> registers A1 model.pkl (TF-IDF + LogReg,
                            C=3) as a sklearn Pipeline, evaluated on dataset v1.
  train_model(version)   -> trains the same A1 recipe on any dataset version.
  evaluate_all()         -> scores every model on every dataset's test split,
                            logs a comparison run per model, and moves the
                            "champion" alias to the best model on the newest data.
  predict()              -> loads models:/therapeutic_class_clf/<version>.

Why a Pipeline: mlflow.sklearn.log_model needs a sklearn estimator, and A2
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
def _log_and_register(pipe: Pipeline, dataset_version: str, source: str,
                      fit_seconds: float, extra_params: Dict[str, Any], log: Log) -> Dict[str, Any]:
    frame = load_dataset(dataset_version)
    val = frame[frame["split"] == "val"]
    test = frame[frame["split"] == "test"]
    val_m, test_m = score(pipe, val), score(pipe, test)
    log(f"{source}: val macro-F1 {val_m['macro_f1']:.4f} | test accuracy "
        f"{test_m['accuracy']:.4f} | test macro-F1 {test_m['macro_f1']:.4f}")

    y_pred = pipe.predict(test["clean_text"])
    report = classification_report(test["label"], y_pred, zero_division=0, digits=3)

    mlflow.set_tracking_uri(config.MLFLOW_URI)
    mlflow.set_experiment(config.TRAINING_EXPERIMENT)
    with mlflow.start_run(run_name=f"{source.split()[0].lower()}-on-{dataset_version}") as run:
        mlflow.set_tags({"dataset_version": dataset_version, "source": source})
        mlflow.log_input(mlflow_dataset(frame, dataset_version), context="training")
        mlflow.log_params({
            "dataset_version": dataset_version,
            "source": source,
            "algorithm": "TF-IDF (1-2 grams) + LogisticRegression",
            "C": config.LOGREG_PARAMS["C"],
            "class_weight": config.LOGREG_PARAMS["class_weight"],
            "solver": config.LOGREG_PARAMS["solver"],
            "tfidf_max_features": config.TFIDF_PARAMS["max_features"],
            "vocabulary_size": len(pipe.named_steps["tfidf"].vocabulary_),
            "n_classes": len(pipe.classes_),
            **extra_params,
        })
        mlflow.log_metrics({
            **{f"val_{k}": v for k, v in val_m.items() if k != "n"},
            **{f"test_{k}": v for k, v in test_m.items() if k != "n"},
            "fit_seconds": fit_seconds,
        })
        mlflow.log_text(report, "classification_report_test.txt")
        info = mlflow.sklearn.log_model(
            pipe, artifact_path="model", registered_model_name=config.REGISTERED_MODEL)

    version = _registry_version_for_run(run.info.run_id)
    client = MlflowClient(tracking_uri=config.MLFLOW_URI)
    client.set_model_version_tag(config.REGISTERED_MODEL, version, "dataset_version", dataset_version)
    client.set_model_version_tag(config.REGISTERED_MODEL, version, "source", source)
    client.set_model_version_tag(config.REGISTERED_MODEL, version, "test_macro_f1", f"{test_m['macro_f1']:.4f}")
    client.update_model_version(
        config.REGISTERED_MODEL, version,
        description=(f"{source}. Trained on dataset {dataset_version}. "
                     f"Test accuracy {test_m['accuracy']:.4f}, macro-F1 {test_m['macro_f1']:.4f}."))
    log(f"Registered {config.REGISTERED_MODEL} version {version}")

    manifest = {
        "version": version,
        "registered_model": config.REGISTERED_MODEL,
        "dataset_version": dataset_version,
        "source": source,
        "created_at": now(),
        "mlflow_run_id": run.info.run_id,
        "mlflow_experiment_id": run.info.experiment_id,
        "model_uri": f"models:/{config.REGISTERED_MODEL}/{version}",
        "artifact_uri": info.model_uri,
        "fit_seconds": round(fit_seconds, 1),
        "val": val_m,
        "test": test_m,
        "n_classes": int(len(pipe.classes_)),
    }
    _MODEL_CACHE[version] = pipe

    def _save(state: Dict[str, Any]) -> None:
        state["models"][version] = manifest
        state["evaluations"] = [e for e in state["evaluations"]
                                if not (e["model_version"] == version and e["dataset_version"] == dataset_version)]
        state["evaluations"].append({"model_version": version, "trained_on": dataset_version,
                                     "dataset_version": dataset_version, "split": "test", **test_m})
    update_state(_save)
    return manifest


def import_a1_model(log: Log) -> Dict[str, Any]:
    if not config.A1_BUNDLE.exists():
        raise FileNotFoundError(
            f"A1 bundle not found at {config.A1_BUNDLE}. Copy models/model.pkl from A1/A2 into workspace/a1/.")
    bundle = joblib.load(config.A1_BUNDLE)
    pipe = a1_bundle_to_pipeline(bundle)
    meta = bundle.get("meta", {})
    log(f"Loaded A1 bundle: {len(pipe.classes_)} classes, "
        f"A1 reported test accuracy {meta.get('test_accuracy', float('nan')):.4f}")
    manifest = _log_and_register(
        pipe, "v1", "A1 bundle (model.pkl)", 0.0,
        {"a1_reported_test_accuracy": meta.get("test_accuracy"),
         "a1_reported_test_macro_f1": meta.get("test_macro_f1"),
         "a1_sklearn_version": meta.get("sklearn_version")}, log)
    gap = abs(manifest["test"]["accuracy"] - float(meta.get("test_accuracy", manifest["test"]["accuracy"])))
    if gap > 0.002:
        log(f"WARNING: test accuracy differs from A1 by {gap:.4f}. The rebuilt v1 split may "
            "not match A1 exactly (check the raw CSV is the same file).")
    else:
        log("Rebuilt v1 test split reproduces the A1 test accuracy.")
    return manifest


def train_model(dataset_version: str, log: Log) -> Dict[str, Any]:
    frame = load_dataset(dataset_version)
    train = frame[frame["split"] == "train"]
    log(f"Training A1 recipe on dataset {dataset_version}: {len(train):,} rows...")
    pipe = build_pipeline()
    t0 = time.time()
    pipe.fit(train["clean_text"], train["label"])
    fit_s = time.time() - t0
    log(f"Fit in {fit_s:.1f}s")
    return _log_and_register(pipe, dataset_version, "Retrained with A1 recipe", fit_s, {}, log)


# -----------------------------------------------------------------------------
# Loading + cross evaluation
# -----------------------------------------------------------------------------
def get_model(version: str) -> Pipeline:
    version = str(version)
    if version not in _MODEL_CACHE:
        mlflow.set_tracking_uri(config.MLFLOW_URI)
        _MODEL_CACHE[version] = mlflow.sklearn.load_model(f"models:/{config.REGISTERED_MODEL}/{version}")
    return _MODEL_CACHE[version]


def evaluate_all(log: Log) -> List[Dict[str, Any]]:
    state = read_state()
    if not state["models"]:
        raise RuntimeError("Register at least one model first.")
    frames = {v: load_dataset(v) for v in sorted(state["datasets"])}
    tests = {v: f[f["split"] == "test"] for v, f in frames.items()}
    rows: List[Dict[str, Any]] = []

    mlflow.set_tracking_uri(config.MLFLOW_URI)
    mlflow.set_experiment(config.EVALUATION_EXPERIMENT)
    for mv, m in sorted(state["models"].items(), key=lambda kv: int(kv[0])):
        pipe = get_model(mv)
        with mlflow.start_run(run_name=f"model-v{mv}-cross-eval"):
            mlflow.set_tags({"model_version": mv, "trained_on": m["dataset_version"]})
            mlflow.log_param("model_uri", m["model_uri"])
            mlflow.log_param("trained_on", m["dataset_version"])
            for dv, test in tests.items():
                s = score(pipe, test)
                rows.append({"model_version": mv, "trained_on": m["dataset_version"],
                             "dataset_version": dv, "split": "test", **s})
                mlflow.log_input(mlflow_dataset(frames[dv], dv), context=f"evaluation_{dv}")
                mlflow.log_metrics({f"{k}_on_{dv}": v for k, v in s.items() if k != "n"})
                log(f"model v{mv} (trained on {m['dataset_version']}) on {dv} test: "
                    f"acc {s['accuracy']:.4f} | macro-F1 {s['macro_f1']:.4f}")

    # Champion = best macro-F1 on the newest dataset version (the data we expect now)
    newest = sorted(tests)[-1]
    best = max((r for r in rows if r["dataset_version"] == newest), key=lambda r: r["macro_f1"])
    client = MlflowClient(tracking_uri=config.MLFLOW_URI)
    client.set_registered_model_alias(config.REGISTERED_MODEL, "champion", best["model_version"])
    client.update_registered_model(
        config.REGISTERED_MODEL,
        description=("Therapeutic class classifier (TF-IDF + LogisticRegression). "
                     f"Champion = best test macro-F1 on dataset {newest}: version {best['model_version']}."))
    log(f"Alias 'champion' -> version {best['model_version']} (best macro-F1 on {newest})")

    def _save(state: Dict[str, Any]) -> None:
        state["evaluations"] = rows
        state["champion"] = best["model_version"]
    update_state(_save)
    return rows


# -----------------------------------------------------------------------------
# Prediction
# -----------------------------------------------------------------------------
def predict(model_version: str, generic_text: str, brand_text: str = "", top_k: int = 3) -> Dict[str, Any]:
    pipe = get_model(model_version)
    t0 = time.time()
    processed = build_text(generic_text, brand_text or "")
    if not processed:
        raise ValueError("Nothing usable left after cleaning. Paste English monograph text.")
    proba = pipe.predict_proba([processed])[0]
    order = np.argsort(proba)[::-1][:top_k]
    ranked = [{"label": str(pipe.classes_[i]), "probability": round(float(proba[i]), 4)} for i in order]
    vocab = pipe.named_steps["tfidf"].vocabulary_
    tokens = processed.split()
    return {
        "model_version": str(model_version),
        "prediction": ranked[0]["label"],
        "confidence": ranked[0]["probability"],
        "top_k": ranked,
        "n_tokens": len(tokens),
        "oov_rate": round(sum(t not in vocab for t in tokens) / max(len(tokens), 1), 4),
        "processed_preview": processed[:240],
        "latency_ms": round((time.time() - t0) * 1000, 1),
    }


def model_version_or_champion(version: Optional[str]) -> str:
    state = read_state()
    if version:
        return str(version)
    if state.get("champion"):
        return str(state["champion"])
    if state["models"]:
        return max(state["models"], key=int)
    raise RuntimeError("No model registered yet.")

