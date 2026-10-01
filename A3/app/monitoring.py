"""
Prometheus metrics for Grafana.

Two kinds of metrics:
  * Snapshot gauges (dataset stats, model metrics, drift) are rebuilt from
    state.json by sync_from_state(). /metrics calls it whenever state.json
    changes, so gauges are correct even right after a container restart.
  * Live serving metrics (prediction counts, latency, confidence) are counted
    in-process as predictions arrive.
"""

from typing import Any, Dict

from prometheus_client import Counter, Gauge, Histogram

from app.config import PSI_THRESHOLD, STATE_PATH
from app.state import read_state

# ---- Dataset statistics -----------------------------------------------------
DATASET_ROWS = Gauge("a3_dataset_rows", "Rows in a dataset version", ["dataset_version"])
DATASET_GENERICS = Gauge("a3_dataset_generics", "Unique generics (documents)", ["dataset_version"])
DATASET_CLASSES = Gauge("a3_dataset_classes", "Therapeutic classes", ["dataset_version"])
DATASET_MEAN_TOKENS = Gauge("a3_dataset_mean_tokens", "Mean tokens per document after lemmatization", ["dataset_version"])
DATASET_MEDIAN_TOKENS = Gauge("a3_dataset_median_tokens", "Median tokens per document", ["dataset_version"])
DATASET_SPLIT_ROWS = Gauge("a3_dataset_split_rows", "Rows per split", ["dataset_version", "split"])
DATASET_CLASS_SHARE = Gauge("a3_dataset_class_share", "Share of rows per class", ["dataset_version", "label"])
DATASET_COUNT = Gauge("a3_dataset_versions_total", "Number of dataset versions")

# ---- Model performance ------------------------------------------------------
MODEL_COUNT = Gauge("a3_model_versions_total", "Number of registered model versions")
MODEL_METRIC = Gauge(
    "a3_model_metric", "Model metric on a dataset split",
    ["model_version", "trained_on", "eval_dataset", "split", "metric"])
CHAMPION = Gauge("a3_champion_model_version", "Registry version holding the champion alias")

# ---- Drift ------------------------------------------------------------------
DRIFT_PSI = Gauge("a3_drift_psi", "Population Stability Index", ["feature"])
DRIFT_KS = Gauge("a3_drift_ks", "Kolmogorov-Smirnov statistic", ["feature"])
DRIFT_JS = Gauge("a3_drift_js", "Jensen-Shannon divergence", ["feature"])
DRIFT_MEAN = Gauge("a3_drift_feature_mean", "Signal mean on reference vs current", ["feature", "side"])
DRIFT_BREACH = Gauge("a3_drift_breach", "1 when any PSI exceeds the threshold")
DRIFT_MAX_PSI = Gauge("a3_drift_max_psi", "Largest PSI across signals")
DRIFT_THRESHOLD = Gauge("a3_drift_threshold", "PSI threshold")

# ---- Live serving -----------------------------------------------------------
PREDICTIONS = Counter("a3_predictions_total", "Prediction requests", ["model_version", "status"])
PREDICTED_CLASS = Counter("a3_predicted_class_total", "Predictions per class", ["model_version", "label"])
LATENCY = Histogram("a3_prediction_latency_seconds", "Prediction latency", ["model_version"],
                    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5))
CONFIDENCE = Histogram("a3_prediction_confidence", "Top-1 probability", ["model_version"],
                       buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0))

_last_mtime: float = -1.0


def sync_from_state(state: Dict[str, Any] | None = None) -> None:
    state = state or read_state()
    for g in (DATASET_ROWS, DATASET_GENERICS, DATASET_CLASSES, DATASET_MEAN_TOKENS,
              DATASET_MEDIAN_TOKENS, DATASET_SPLIT_ROWS, DATASET_CLASS_SHARE, MODEL_METRIC,
              DRIFT_PSI, DRIFT_KS, DRIFT_JS, DRIFT_MEAN):
        g.clear()

    for v, m in state["datasets"].items():
        s = m["stats"]
        DATASET_ROWS.labels(v).set(s["rows"])
        DATASET_GENERICS.labels(v).set(s["generics"])
        DATASET_CLASSES.labels(v).set(s["classes"])
        DATASET_MEAN_TOKENS.labels(v).set(s["mean_tokens"])
        DATASET_MEDIAN_TOKENS.labels(v).set(s["median_tokens"])
        for split, n in s["split_rows"].items():
            DATASET_SPLIT_ROWS.labels(v, split).set(n)
        for label, share in m.get("class_share", {}).items():
            DATASET_CLASS_SHARE.labels(v, label).set(share)
    DATASET_COUNT.set(len(state["datasets"]))

    MODEL_COUNT.set(len(state["models"]))
    for e in state["evaluations"]:
        for metric in ("accuracy", "macro_f1", "weighted_f1", "mean_confidence"):
            MODEL_METRIC.labels(e["model_version"], e["trained_on"], e["dataset_version"],
                                e["split"], metric).set(e[metric])
    for v, m in state["models"].items():
        for metric in ("accuracy", "macro_f1", "weighted_f1"):
            MODEL_METRIC.labels(v, m["dataset_version"], m["dataset_version"], "val", metric).set(m["val"][metric])
    CHAMPION.set(int(state["champion"]) if state.get("champion") else 0)

    DRIFT_THRESHOLD.set(PSI_THRESHOLD)
    d = state.get("drift")
    if d:
        for name, f in d["features"].items():
            DRIFT_PSI.labels(name).set(f["psi"])
            DRIFT_KS.labels(name).set(f["ks"])
            DRIFT_JS.labels(name).set(f["js"])
            DRIFT_MEAN.labels(name, "reference").set(f["reference_mean"])
            DRIFT_MEAN.labels(name, "current").set(f["current_mean"])
        DRIFT_BREACH.set(int(d["breach"]))
        DRIFT_MAX_PSI.set(d["max_psi"])
    else:
        DRIFT_BREACH.set(0)
        DRIFT_MAX_PSI.set(0)


def sync_if_changed() -> None:
    """Cheap check on every Prometheus scrape (every 5 s)."""
    global _last_mtime
    mtime = STATE_PATH.stat().st_mtime if STATE_PATH.exists() else 0.0
    if mtime != _last_mtime:
        sync_from_state()
        _last_mtime = mtime
