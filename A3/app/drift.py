"""
Step 3 - Drift indicators for text data.

PSI / KS / JS need numbers, and your inputs are documents, so drift is measured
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