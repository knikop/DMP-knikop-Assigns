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
