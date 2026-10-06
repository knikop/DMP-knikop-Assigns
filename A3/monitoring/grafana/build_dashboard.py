"""
Generates monitoring/grafana/dashboards/a3_dashboard.json.

Grafana loads that file automatically at startup (see provisioning/dashboards).
Edit panels here and re-run:  python monitoring/grafana/build_dashboard.py
(or edit in the Grafana UI, then Share > Export > Save to file and replace the JSON).
"""

import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus"}
V1, V2 = "#5fb3c1", "#d9963a"   # light enough to read on Grafana's dark theme
_id = 0


def nid() -> int:
    global _id
    _id += 1
    return _id


def target(expr, legend="", instant=False, ref="A"):
    t = {"refId": ref, "datasource": DS, "expr": expr, "legendFormat": legend}
    if instant:
        t.update({"instant": True, "range": False})
    return t


def thresholds(*steps):
    return {"mode": "absolute", "steps": [{"color": c, "value": v} for c, v in steps]}


def version_colors():
    return [{"matcher": {"id": "byRegexp", "options": f".*{v}.*"},
             "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": c}}]}
            for v, c in (("v1", V1), ("v2", V2))]


def row(title, y):
    return {"id": nid(), "type": "row", "title": title, "collapsed": False,
            "gridPos": {"h": 1, "w": 24, "x": 0, "y": y}, "panels": []}


def text(title, content, x, y, w, h):
    return {"id": nid(), "type": "text", "title": title, "gridPos": {"h": h, "w": w, "x": x, "y": y},
            "options": {"mode": "markdown", "content": content}}


def stat(title, targets, x, y, w, h, unit="none", decimals=None, steps=None, mappings=None,
         description="", overrides=None, color_mode="value"):
    d = {"unit": unit, "color": {"mode": "thresholds"},
         "thresholds": thresholds(*(steps or [(V1, None)])), "mappings": mappings or []}
    if decimals is not None:
        d["decimals"] = decimals
    return {"id": nid(), "type": "stat", "title": title, "description": description, "datasource": DS,
            "gridPos": {"h": h, "w": w, "x": x, "y": y}, "targets": targets,
            "fieldConfig": {"defaults": d, "overrides": overrides or []},
            "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                        "colorMode": color_mode, "graphMode": "none", "textMode": "value_and_name",
                        "justifyMode": "auto", "orientation": "auto", "wideLayout": True,
                        "showPercentChange": False}}


def bargauge(title, targets, x, y, w, h, unit="none", decimals=None, mn=0, mx=None, steps=None,
             overrides=None, description="", color_mode="thresholds", name_placement="top"):
    d = {"unit": unit, "min": mn, "color": {"mode": color_mode},
         "thresholds": thresholds(*(steps or [(V1, None)]))}
    if color_mode == "fixed":
        d["color"]["fixedColor"] = "#5b6b70"
    if mx is not None:
        d["max"] = mx
    if decimals is not None:
        d["decimals"] = decimals
    return {"id": nid(), "type": "bargauge", "title": title, "description": description, "datasource": DS,
            "gridPos": {"h": h, "w": w, "x": x, "y": y}, "targets": targets,
            "fieldConfig": {"defaults": d, "overrides": overrides or []},
            "options": {"orientation": "horizontal", "displayMode": "basic", "valueMode": "color",
                        "namePlacement": name_placement, "showUnfilled": True, "sizing": "manual",
                        "minVizHeight": 10, "minVizWidth": 8, "maxVizHeight": 22,
                        "text": {"titleSize": 12, "valueSize": 16},
                        "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False}}}


def timeseries(title, targets, x, y, w, h, unit="none", steps=None, threshold_line=False, description=""):
    custom = {"drawStyle": "line", "lineWidth": 2, "fillOpacity": 8, "showPoints": "never",
              "spanNulls": True, "axisSoftMin": 0}
    if threshold_line:
        custom["thresholdsStyle"] = {"mode": "line+area"}
    return {"id": nid(), "type": "timeseries", "title": title, "description": description, "datasource": DS,
            "gridPos": {"h": h, "w": w, "x": x, "y": y}, "targets": targets,
            "fieldConfig": {"defaults": {"unit": unit, "color": {"mode": "palette-classic"}, "custom": custom,
                                         "thresholds": thresholds(*(steps or [("transparent", None)]))},
                            "overrides": []},
            "options": {"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
                        "tooltip": {"mode": "multi", "sort": "desc"}}}


PSI_STEPS = [("green", None), ("#e0b400", 0.1), ("red", 0.2)]
F1_STEPS = [("red", None), ("#e0b400", 0.5), ("green", 0.7)]

STORY = """**What this dashboard shows.** Dataset **v1** reproduces the A1 data: every brand row, labelled with one of the kept therapeutic classes, with all five clinical sections of the monograph. Dataset **v2** keeps the same rows, labels and train/val/test split, but only *Indications* and *Dosage & Administration* survive, as if the data came from a leaner source.

Read it top to bottom. **Dataset statistics** show what changed in the data. **Model performance** shows what that change cost each registered model version, and whether retraining on v2 recovers it. **Drift indicators** show whether monitoring would have caught the change before accuracy fell. **Live serving** tracks predictions made from the control center at http://localhost:8000.
<span style="color:#5fb3c1">&#9632;</span> v1 &nbsp; <span style="color:#d9963a">&#9632;</span> v2"""


def build():
    p = []
    p.append(text("The story", STORY, 0, 0, 24, 6))

    # ------------------------------------------------ Dataset statistics
    p.append(row("Dataset statistics", 6))
    p.append(stat("Dataset versions", [target("a3_dataset_versions_total", "versions", True)], 0, 7, 4, 5))
    p.append(stat("Classes in $dataset_version", [target('a3_dataset_classes{dataset_version="$dataset_version"}', "classes", True)], 4, 7, 4, 5))
    p.append(stat("Generics in $dataset_version", [target('a3_dataset_generics{dataset_version="$dataset_version"}', "generics", True)], 8, 7, 4, 5))
    p.append(bargauge("Rows per dataset version", [target("a3_dataset_rows", "{{dataset_version}}", True)],
                      12, 7, 6, 5, overrides=version_colors(),
                      description="Same rows in both versions: the drift is in the text, not the sample."))
    p.append(bargauge("Mean tokens per document", [target("a3_dataset_mean_tokens", "{{dataset_version}}", True)],
                      18, 7, 6, 5, decimals=0, overrides=version_colors(),
                      description="Lemmatized tokens per brand row. v2 documents are much shorter."))
    p.append(bargauge("Top 10 classes by share of rows ($dataset_version)",
                      [target('topk(10, a3_dataset_class_share{dataset_version="$dataset_version"})', "{{label}}", True)],
                      0, 12, 14, 11, unit="percentunit", decimals=1, mx=0.07, name_placement="left",
                      description="Class imbalance explains why macro-F1 sits below accuracy."))
    p.append(bargauge("Rows per split ($dataset_version)",
                      [target('a3_dataset_split_rows{dataset_version="$dataset_version"}', "{{split}}", True)],
                      14, 12, 10, 5, decimals=0,
                      description="Grouped split on Generic_URL: no generic appears in two splits."))
    p.append(stat("Median tokens per document",
                  [target("a3_dataset_median_tokens", "{{dataset_version}}", True)],
                  14, 17, 10, 6, decimals=0, overrides=version_colors(), color_mode="background"))

    # ------------------------------------------------ Model performance
    p.append(row("Model performance", 23))
    p.append(stat("Champion model version", [target("a3_champion_model_version", "champion", True)], 0, 24, 4, 6,
                  description="Registry version holding the 'champion' alias: best macro-F1 on the newest dataset."))
    p.append(stat("Registered model versions", [target("a3_model_versions_total", "versions", True)], 4, 24, 4, 6))
    p.append(bargauge("Test macro-F1: every model on every dataset",
                      [target('a3_model_metric{split="test",metric="macro_f1"}',
                              "model {{model_version}} on {{eval_dataset}}", True)],
                      8, 24, 16, 6, decimals=3, mx=1, steps=F1_STEPS,
                      description="Rows where the model was trained on one version and scored on the other show the cost of drift."))
    for i, (metric, name, unit) in enumerate((("accuracy", "Test accuracy", "percentunit"),
                                              ("macro_f1", "Test macro-F1", "none"),
                                              ("mean_confidence", "Mean top-1 confidence", "percentunit"))):
        p.append(bargauge(f"{name} on $dataset_version",
                          [target(f'a3_model_metric{{split="test",metric="{metric}",eval_dataset="$dataset_version"}}',
                                  "model {{model_version}} (trained on {{trained_on}})", True)],
                          i * 8, 30, 8, 7, unit=unit, decimals=3 if unit == "none" else 1, mx=1,
                          overrides=version_colors(), color_mode="fixed"))

    # ------------------------------------------------ Drift indicators
    p.append(row("Drift indicators", 37))
    p.append(stat("Drift status", [target("a3_drift_breach", "status", True)], 0, 38, 6, 6,
                  steps=[("green", None), ("red", 1)], color_mode="background",
                  mappings=[{"type": "value", "options": {
                      "0": {"text": "No breach", "color": "green", "index": 0},
                      "1": {"text": "DRIFT BREACH", "color": "red", "index": 1}}}]))
    p.append(stat("Largest PSI", [target("a3_drift_max_psi", "max PSI", True)], 6, 38, 5, 6,
                  decimals=3, steps=PSI_STEPS,
                  description="PSI < 0.10 stable, 0.10 to 0.20 moderate, > 0.20 significant."))
    p.append(stat("PSI threshold", [target("a3_drift_threshold", "threshold", True)], 11, 38, 3, 6, decimals=2))
    p.append(bargauge("PSI by signal", [target("a3_drift_psi", "{{feature}}", True)], 14, 38, 10, 6,
                      decimals=3, steps=PSI_STEPS, mx=1,
                      description="Bars are capped at 1; very large PSI values mean the distributions barely overlap."))
    p.append(bargauge("KS statistic by signal", [target('a3_drift_ks{feature!="label"}', "{{feature}}", True)],
                      0, 44, 8, 6, decimals=3, mx=1, steps=[("green", None), ("#e0b400", 0.1), ("red", 0.3)]))
    p.append(bargauge("Jensen-Shannon divergence by signal", [target("a3_drift_js", "{{feature}}", True)],
                      8, 44, 8, 6, decimals=3, mx=1, steps=[("green", None), ("#e0b400", 0.05), ("red", 0.1)]))
    p.append(stat("Document length: reference vs current",
                  [target('a3_drift_feature_mean{feature="n_tokens"}', "{{side}}", True)],
                  16, 44, 8, 6, decimals=0,
                  description="Mean tokens per test document in the reference (v1) and current (v2) data."))
    p.append(timeseries("PSI over time", [target("a3_drift_psi", "{{feature}}")], 0, 50, 24, 7,
                        steps=[("transparent", None), ("red", 0.2)], threshold_line=True,
                        description="Each drift evaluation updates these values; the red band is the breach zone."))

    # ------------------------------------------------ Live serving
    p.append(row("Live serving", 57))
    p.append(timeseries("Predictions per minute",
                        [target('sum by (model_version) (rate(a3_predictions_total{status="success"}[5m])) * 60',
                                "version {{model_version}}")], 0, 58, 6, 7, unit="short"))
    p.append(timeseries("p95 prediction latency",
                        [target("histogram_quantile(0.95, sum by (le, model_version) (rate(a3_prediction_latency_seconds_bucket[5m])))",
                                "version {{model_version}}")], 6, 58, 6, 7, unit="s"))
    p.append(timeseries("Median prediction confidence",
                        [target("histogram_quantile(0.5, sum by (le, model_version) (rate(a3_prediction_confidence_bucket[5m])))",
                                "version {{model_version}}")], 12, 58, 6, 7, unit="percentunit"))
    p.append(bargauge("Most predicted classes",
                      [target("topk(5, sum by (label) (a3_predicted_class_total))", "{{label}}", True)],
                      18, 58, 6, 7, decimals=0))

    return {
        "id": None,
        "uid": "a3-therapeutic",
        "title": "A3 Therapeutic class monitoring",
        "description": "Dataset versions, model versions and drift for the therapeutic class classifier.",
        "tags": ["a3", "mlflow", "drift", "therapeutic-class"],
        "timezone": "browser",
        "editable": True,
        "graphTooltip": 1,
        "schemaVersion": 39,
        "version": 1,
        "refresh": "10s",
        "time": {"from": "now-1h", "to": "now"},
        "annotations": {"list": []},
        "templating": {"list": [{
            "name": "dataset_version", "label": "Dataset version", "type": "query",
            "datasource": DS,
            "definition": "label_values(a3_dataset_rows, dataset_version)",
            "query": {"query": "label_values(a3_dataset_rows, dataset_version)",
                      "refId": "PrometheusVariableQueryEditor-VariableQuery"},
            "refresh": 2, "sort": 1, "includeAll": False, "multi": False, "hide": 0,
            "current": {}, "options": [],
        }]},
        "panels": p,
    }


if __name__ == "__main__":
    out = Path(__file__).parent / "dashboards" / "a3_dashboard.json"
    out.write_text(json.dumps(build(), indent=2), encoding="utf-8")
    print(f"Wrote {out}")