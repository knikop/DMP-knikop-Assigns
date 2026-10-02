"""
Generates monitoring/grafana/dashboards/a3_dashboard.json.

Grafana loads that file automatically at startup (see provisioning/dashboards).
Edit panels here and re-run:  python monitoring/grafana/build_dashboard.py
(or edit in the Grafana UI, then Share > Export > Save to file and replace the JSON).
"""

import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus"}
V1, V2 = "#0f4c5c", "#b7791f"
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
         "thresholds": thresholds(*(steps or [("#0f4c5c", None)])), "mappings": mappings or []}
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
             overrides=None, description="", color_mode="thresholds"):
    d = {"unit": unit, "min": mn, "color": {"mode": color_mode},
         "thresholds": thresholds(*(steps or [("#0f4c5c", None)]))}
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
                        "namePlacement": "left", "showUnfilled": True, "sizing": "auto",
                        "minVizHeight": 16, "minVizWidth": 8, "maxVizHeight": 300,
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
<span style="color:#0f4c5c">&#9632;</span> v1 &nbsp; <span style="color:#b7791f">&#9632;</span> v2"""


