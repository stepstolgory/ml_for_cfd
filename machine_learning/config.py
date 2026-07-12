"""
Config file for SP->DP machine learning pipeline
Paths are resolved relative to this file
"""

from __future__ import annotations

import os

# ------------------------
# Constants
# ------------------------
MAX_SIDE_LENGTH: int = 1024
# -----------------------
# Paths
# -----------------------

ML_DIR = os.path.dirname(os.path.abspath(__file__))  # Folder path for current file
PROJECT_ROOT = os.path.dirname(ML_DIR)  # Root folder for the entire project
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# Dataset folder for training
DATASET_DIR = os.path.join(DATA_DIR, "datasets/dataset_5e6")
INDEX_CSV = os.path.join(DATASET_DIR, "dataset_index.csv")

CACHE_DIR = os.path.join(ML_DIR, "_cache")  # Cache large data files for faster access
CSV_OUT_DIR = os.path.join(RESULTS_DIR, "ML_out/mixed_tol")
FIGS_DIR = os.path.join(RESULTS_DIR, "figs/ML/mixed_tol")

for _d in (CACHE_DIR, CSV_OUT_DIR, FIGS_DIR):
    os.makedirs(_d, exist_ok=True)

# Reproducibility
SEED = 0
