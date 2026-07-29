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

# Dataset folder for training.
#
# Which sweep a run used has to be recoverable after the fact: the ARCHER2 job that
# produced results/ML_out/cfd-correction-14489066.out trained on dataset_converged
# while this file said dataset_5e6, and nothing in the job script or the log recorded
# the difference -- so the run could not be reproduced from its own output. Pick the
# sweep with CFD_DATASET (or set_dataset() from a --dataset flag) and log the result.
#
# Kept current deliberately. This sat at "dataset_converged" for a day after that sweep
# was retired for an unconverged DP reference, which is the same shape of trap as the
# incident described above -- anything reaching config without passing --dataset (a bare
# `python data.py` cache warm, a diagnostic, a notebook) would have silently used a
# sweep whose absolute numbers are not quotable. Move this whenever the sweep moves.
DEFAULT_DATASET = "dataset_spdpconv"
DATASET_NAME = os.environ.get("CFD_DATASET", DEFAULT_DATASET)
DATASET_DIR = os.path.join(DATA_DIR, "datasets", DATASET_NAME)
INDEX_CSV = os.path.join(DATASET_DIR, "dataset_index.csv")

CACHE_DIR = os.path.join(ML_DIR, "_cache")  # Cache large data files for faster access
CSV_OUT_DIR = os.path.join(RESULTS_DIR, "ML_out/mixed_tol")
FIGS_DIR = os.path.join(RESULTS_DIR, "figs/ML/mixed_tol")

for _d in (CACHE_DIR, CSV_OUT_DIR, FIGS_DIR):
    os.makedirs(_d, exist_ok=True)


def set_dataset(name: str) -> None:
    """Point the pipeline at a different sweep under data/datasets/.

    Call this before loading any data (e.g. straight after parsing --dataset).
    Consumers read config.DATASET_DIR / config.INDEX_CSV at call time rather than
    binding them as default arguments, so rebinding here takes effect everywhere.
    """
    global DATASET_NAME, DATASET_DIR, INDEX_CSV
    DATASET_NAME = name
    DATASET_DIR = os.path.join(DATA_DIR, "datasets", name)
    INDEX_CSV = os.path.join(DATASET_DIR, "dataset_index.csv")


def describe_dataset() -> str:
    """One-line provenance string -- print it into every run's log."""
    return f"dataset={DATASET_NAME} dir={DATASET_DIR}"

# Reproducibility
SEED = 0
