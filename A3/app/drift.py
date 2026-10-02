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


def evaluate_drift(reference: str, current: str, log: Log) -> Dict[str, Any]:
    ref_all, cur_all = load_dataset(reference), load_dataset(current)
    ref = ref_all[ref_all["split"] == "test"]
    cur = cur_all[cur_all["split"] == "test"]
    log(f"Comparing {reference} (reference, {len(ref)} test rows) vs {current} (current, {len(cur)} rows)")

    features: Dict[str, Dict[str, float]] = {}
    features["n_tokens"] = numeric_drift(ref["n_tokens"].to_numpy(float), cur["n_tokens"].to_numpy(float))

    model_version = _reference_model_version(reference)
    if model_version:
        pipe = get_model(model_version)
        vocab = pipe.named_steps["tfidf"].vocabulary_

        def oov(texts: pd.Series) -> np.ndarray:
            out = []
            for t in texts:
                toks = t.split()
                out.append(sum(w not in vocab for w in toks) / max(len(toks), 1))
            return np.asarray(out)

        features["oov_rate"] = numeric_drift(oov(ref["clean_text"]), oov(cur["clean_text"]))
        features["confidence"] = numeric_drift(
            pipe.predict_proba(ref["clean_text"]).max(axis=1),
            pipe.predict_proba(cur["clean_text"]).max(axis=1))
        log(f"OOV and confidence measured with model v{model_version}")
    else:
        log("No model registered yet: skipping oov_rate and confidence drift")

    features["label"] = categorical_drift(ref["label"], cur["label"])

    worst = max(features, key=lambda f: features[f]["psi"])
    breach = features[worst]["psi"] > config.PSI_THRESHOLD
    for name, f in features.items():
        log(f"{name:11s} PSI {f['psi']:.3f} | KS {f['ks']:.3f} | JS {f['js']:.3f} | "
            f"mean {f['reference_mean']:.3f} -> {f['current_mean']:.3f}")

    result = {
        "reference": reference,
        "current": current,
        "reference_model_version": model_version,
        "threshold": config.PSI_THRESHOLD,
        "features": features,
        "worst_feature": worst,
        "max_psi": features[worst]["psi"],
        "breach": bool(breach),
        "evaluated_at": now(),
    }

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "latest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (config.REPORTS_DIR / "latest.html").write_text(report_html(result), encoding="utf-8")

    mlflow.set_tracking_uri(config.MLFLOW_URI)
    mlflow.set_experiment(config.DRIFT_EXPERIMENT)
    with mlflow.start_run(run_name=f"drift-{reference}-to-{current}{'-BREACH' if breach else ''}") as run:
        mlflow.set_tags({"reference": reference, "current": current, "breach": str(breach)})
        mlflow.log_input(mlflow_dataset(ref_all, reference), context="drift_reference")
        mlflow.log_input(mlflow_dataset(cur_all, current), context="drift_current")
        mlflow.log_params({"reference": reference, "current": current,
                           "threshold": config.PSI_THRESHOLD,
                           "reference_model_version": model_version or "none"})
        for name, f in features.items():
            mlflow.log_metrics({f"{name}_{k}": v for k, v in f.items()})
        mlflow.log_metric("max_psi", result["max_psi"])
        mlflow.log_metric("breach", int(breach))
        mlflow.log_artifact(str(config.REPORTS_DIR / "latest.html"), artifact_path="drift_report")
    result["mlflow_run_id"] = run.info.run_id
    result["mlflow_experiment_id"] = run.info.experiment_id
    log(f"{'BREACH' if breach else 'No breach'}: worst signal {worst} (PSI {result['max_psi']:.3f})")

    def _save(state: Dict[str, Any]) -> None:
        state["drift"] = result
    update_state(_save)
    return result


def report_html(r: Dict[str, Any]) -> str:
    rows = "".join(
        f"<tr><td>{html.escape(n)}</td><td>{f['psi']:.3f}</td><td>{f['ks']:.3f}</td>"
        f"<td>{f['js']:.3f}</td><td>{f['reference_mean']:.3f}</td><td>{f['current_mean']:.3f}</td>"
        f"<td>{'breach' if f['psi'] > r['threshold'] else 'ok'}</td></tr>"
        for n, f in r["features"].items())
    status = "Drift breach" if r["breach"] else "No drift breach"
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Drift report {r['reference']} to {r['current']}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:820px;margin:40px auto;padding:0 20px;color:#1d2a33}}
table{{border-collapse:collapse;width:100%}}td,th{{padding:8px 10px;border-bottom:1px solid #d5dde2;text-align:left}}
th{{font-weight:600}}.s{{font-size:1.3rem;font-weight:700;color:{'#b3261e' if r['breach'] else '#1f7a4d'}}}</style></head>
<body><h1>Drift report</h1><p class="s">{status}</p>
<p>Reference dataset <b>{r['reference']}</b> vs current <b>{r['current']}</b> (test splits).
Threshold PSI &gt; {r['threshold']}. Reference model version: {r['reference_model_version']}.
Evaluated {r['evaluated_at']}.</p>
<table><tr><th>Signal</th><th>PSI</th><th>KS</th><th>JS</th><th>Reference mean</th><th>Current mean</th><th>Status</th></tr>{rows}</table>
<p>For the label signal the "mean" columns show the number of distinct classes.</p></body></html>"""
