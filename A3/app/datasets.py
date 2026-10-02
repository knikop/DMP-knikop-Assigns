"""
Step 1 - Dataset versioning.

build_dataset_version("v1") reproduces the A1 notebook (cells 13, 17, 19):
label assignment, text assembly, spaCy lemmatization once per generic, and
the grouped, stratified 70/15/15 split on Generic_URL.

build_dataset_version("v2") repeats the same pipeline with fewer text sections
(see config.DATASET_VERSIONS). Labels, rows and split assignment are identical,
so any change in model behaviour comes from the text drift alone.

Each version is:
  * saved to workspace/datasets/medicine_<version>/ (data.csv.gz, manifest.json,
    class_distribution.csv, examples.json), and
  * logged as its own run in the MLflow experiment "therapeutic_datasets" with
    mlflow.log_input (name + content digest + schema), params, metrics and
    artifacts. That run table is the dataset version history.
"""

import json
from collections import Counter
from typing import Any, Callable, Dict, List, Optional

import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split

from app import config
from app.preprocessing import clean_text, lemmatize_batch
from app.state import now, update_state

Log = Callable[[str], None]


def dataset_dir(version: str):
    return config.DATASETS_DIR / f"medicine_{version}"


def dataset_name(version: str) -> str:
    return f"medicine_{version}"


# -----------------------------------------------------------------------------
# A1 logic, reproduced verbatim
# -----------------------------------------------------------------------------
def split_classes(s: Any) -> List[str]:
    s = str(s).strip()
    if s in config.PROTECT:
        return [config.PROTECT[s]]
    return [p.strip() for p in s.split(",") if p.strip()]


def load_labeled_rows(log: Log) -> pd.DataFrame:
    """A1 cell 13: keep single-label rows for classes with >= MIN_GENERICS generics."""
    if not config.RAW_CSV.exists():
        raise FileNotFoundError(
            f"Raw CSV not found at {config.RAW_CSV}. Copy medicine_dataset.csv "
            "from your A1 data/raw/<date>/ folder into workspace/raw/."
        )
    df = pd.read_csv(config.RAW_CSV)
    needed = {"Therapeutic Class", "Generic_URL", *config.GENERIC_TEXT_COLS, *config.BRAND_TEXT_COLS}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Raw CSV is missing columns: {sorted(missing)}")
    log(f"Loaded raw CSV: {len(df):,} rows x {df.shape[1]} columns")

    d = df[df["Therapeutic Class"].notna()].copy()
    gen = d.drop_duplicates(subset="Generic_URL")
    counts: Counter = Counter()
    for s in gen["Therapeutic Class"]:
        counts.update(set(split_classes(s)))
    keep = {k for k, v in counts.items() if v >= config.MIN_GENERICS}

    def assign_label(s: Any) -> Optional[str]:
        hits = set(split_classes(s)) & keep
        return hits.pop() if len(hits) == 1 else None

    d["label"] = d["Therapeutic Class"].apply(assign_label)
    data = d[d["label"].notna()].copy().reset_index(drop=True)
    log(f"Labeled rows: {len(data):,} | generics: {data['Generic_URL'].nunique()} "
        f"| classes: {data['label'].nunique()}  (A1: 10,212 | 939 | 46)")
    return data


def grouped_split(data: pd.DataFrame) -> Dict[str, str]:
    """A1 cell 19: grouped stratified split on Generic_URL, random_state=42."""
    g = data.drop_duplicates(subset="Generic_URL")[["Generic_URL", "label"]].reset_index(drop=True)
    g_train, g_temp = train_test_split(
        g, test_size=0.30, stratify=g["label"], random_state=config.RANDOM_STATE)
    if g_temp["label"].value_counts().min() < 2:
        g_val, g_test = train_test_split(g_temp, test_size=0.50, random_state=config.RANDOM_STATE)
    else:
        g_val, g_test = train_test_split(
            g_temp, test_size=0.50, stratify=g_temp["label"], random_state=config.RANDOM_STATE)
    split_map: Dict[str, str] = {}
    for name, part in (("train", g_train), ("val", g_val), ("test", g_test)):
        split_map.update({u: name for u in part["Generic_URL"]})
    return split_map


# -----------------------------------------------------------------------------
# Version builder
# -----------------------------------------------------------------------------
def build_dataset_version(version: str, log: Log) -> Dict[str, Any]:
    if version not in config.DATASET_VERSIONS:
        raise ValueError(f"Unknown dataset version '{version}'. Choose from {list(config.DATASET_VERSIONS)}")
    spec = config.DATASET_VERSIONS[version]
    log(f"Building dataset {version}: {spec['title']}")

    data = load_labeled_rows(log)

    # Text assembly (A1 cell 13), with the version's generic columns
    data["generic_text"] = data[spec["generic_cols"]].fillna("").agg(" ".join, axis=1)
    data["brand_text"] = data[config.BRAND_TEXT_COLS].fillna("").agg(" ".join, axis=1)

    # Lemmatize once per generic (A1 cell 17)
    uniq = data.drop_duplicates(subset="Generic_URL")[["Generic_URL", "generic_text"]].copy()
    log(f"Lemmatizing {len(uniq)} unique documents with spaCy (takes a few minutes)...")
    uniq["generic_lemma"] = lemmatize_batch([clean_text(t) for t in uniq["generic_text"]])
    data = data.merge(uniq[["Generic_URL", "generic_lemma"]], on="Generic_URL", how="left")
    data["clean_text"] = data["generic_lemma"] + " " + data["brand_text"].map(clean_text)
    data["n_tokens"] = data["clean_text"].str.split().str.len()

    # Split (A1 cell 19). Identical for every version because labels/rows are.
    data["split"] = data["Generic_URL"].map(grouped_split(data))
    parts = {s: set(data.loc[data["split"] == s, "Generic_URL"]) for s in ("train", "val", "test")}
    assert not (parts["train"] & parts["test"]), "LEAKAGE train/test"
    assert not (parts["train"] & parts["val"]), "LEAKAGE train/val"
    split_rows = data["split"].value_counts().to_dict()
    log(f"Split rows: {split_rows}  (A1: train 7162 | val 1530 | test 1520)")

    out = dataset_dir(version)
    out.mkdir(parents=True, exist_ok=True)
    frame = data[["Generic_URL", "label", "split", "clean_text", "n_tokens"]].copy()
    data_path = out / "data.csv.gz"
    frame.to_csv(data_path, index=False, compression="gzip")

    # Class distribution (row share) for Grafana and the report
    class_dist = (frame["label"].value_counts(normalize=True)
                  .rename("share").rename_axis("label").reset_index())
    class_dist.to_csv(out / "class_distribution.csv", index=False)

    # Raw test examples for the prediction UI (one per generic)
    ex = (data[data["split"] == "test"].drop_duplicates("Generic_URL")
          .sample(n=min(40, data[data["split"] == "test"]["Generic_URL"].nunique()),
                  random_state=config.RANDOM_STATE))
    examples = [{"generic_text": r.generic_text[:6000], "brand_text": r.brand_text,
                 "label": r.label, "generic_url": r.Generic_URL} for r in ex.itertuples()]
    (out / "examples.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")

    stats = {
        "rows": int(len(frame)),
        "generics": int(frame["Generic_URL"].nunique()),
        "classes": int(frame["label"].nunique()),
        "mean_tokens": round(float(frame["n_tokens"].mean()), 1),
        "median_tokens": float(frame["n_tokens"].median()),
        "mean_raw_chars": round(float(data["generic_text"].str.len().mean()), 1),
        "majority_share": round(float(class_dist["share"].iloc[0]), 4),
        "split_rows": {k: int(v) for k, v in split_rows.items()},
        "split_generics": {k: len(v) for k, v in parts.items()},
    }

    # ---------------- MLflow: one run per dataset version ----------------
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    mlflow.set_experiment(config.DATASET_EXPERIMENT)
    ml_dataset = mlflow.data.from_pandas(
        frame, source=str(data_path), name=dataset_name(version), targets="label")
    with mlflow.start_run(run_name=f"dataset-{version}") as run:
        mlflow.set_tags({
            "dataset_name": dataset_name(version),
            "dataset_version": version,
            "parent_version": spec["parent"] or "none",
            "mlflow.note.content": spec["description"],
        })
        mlflow.log_input(ml_dataset, context="dataset_version")
        mlflow.log_params({
            "version": version,
            "title": spec["title"],
            "generic_text_columns": ", ".join(spec["generic_cols"]),
            "brand_text_columns": ", ".join(config.BRAND_TEXT_COLS),
            "min_generics": config.MIN_GENERICS,
            "split": "grouped on Generic_URL, 70/15/15, stratified, seed 42",
            "source_file": config.RAW_CSV.name,
        })
        mlflow.log_metrics({
            "rows": stats["rows"], "generics": stats["generics"], "classes": stats["classes"],
            "mean_tokens": stats["mean_tokens"], "median_tokens": stats["median_tokens"],
            "mean_raw_chars": stats["mean_raw_chars"], "majority_share": stats["majority_share"],
            **{f"rows_{k}": v for k, v in stats["split_rows"].items()},
        })
        manifest = {
            "version": version,
            "name": dataset_name(version),
            "title": spec["title"],
            "description": spec["description"],
            "parent": spec["parent"],
            "generic_cols": spec["generic_cols"],
            "path": str(data_path),
            "digest": ml_dataset.digest,
            "created_at": now(),
            "mlflow_run_id": run.info.run_id,
            "mlflow_experiment": config.DATASET_EXPERIMENT,
            "mlflow_experiment_id": run.info.experiment_id,
            "stats": stats,
            "class_share": dict(zip(class_dist["label"], class_dist["share"].round(5))),
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(out / "manifest.json"), artifact_path="dataset")
        mlflow.log_artifact(str(out / "class_distribution.csv"), artifact_path="dataset")
        mlflow.log_artifact(str(out / "examples.json"), artifact_path="dataset")
    log(f"Logged {dataset_name(version)} to MLflow (digest {ml_dataset.digest}, run {run.info.run_id[:8]})")

    def _save(state: Dict[str, Any]) -> None:
        state["datasets"][version] = manifest
    update_state(_save)
    return {k: v for k, v in manifest.items() if k != "class_share"}


def load_dataset(version: str) -> pd.DataFrame:
    path = dataset_dir(version) / "data.csv.gz"
    if not path.exists():
        raise FileNotFoundError(f"Dataset {version} has not been built yet.")
    df = pd.read_csv(path, keep_default_na=False)
    df["n_tokens"] = pd.to_numeric(df["n_tokens"])
    return df


def load_examples(version: str) -> List[Dict[str, Any]]:
    path = dataset_dir(version) / "examples.json"
    if not path.exists():
        raise FileNotFoundError(f"Dataset {version} has not been built yet.")
    return json.loads(path.read_text(encoding="utf-8"))


def mlflow_dataset(frame: pd.DataFrame, version: str):
    """Re-create the MLflow dataset object so training/eval runs link to the same digest."""
    return mlflow.data.from_pandas(
        frame, source=str(dataset_dir(version) / "data.csv.gz"),
        name=dataset_name(version), targets="label")

