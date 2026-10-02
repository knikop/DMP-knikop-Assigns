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

