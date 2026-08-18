"""Repo-relative paths, so a diagnostic runs from any checkout.

Every script in this directory used to open with

    sys.path.insert(0, "/home/smikoyan/summer_internship/machine_learning")

which is Machine B. On Machine A the repo is `~/projects/ml_in_cfd`, so none of them
ran there at all -- the claim was in the repo and the evidence could not be re-derived
on whichever machine you happened to be sitting at. That is the exact failure this
directory was created to prevent, so the paths are derived from this file instead.

The dataset follows `CFD_DATASET` when it is set, which is what makes a diagnostic
re-runnable against a newer sweep without editing it:

    CFD_DATASET=dataset_spdpconv ../../.venv/bin/python poisson_check.py

Each script passes the sweep it was *originally* run on as the default, so running it
bare still reproduces the number recorded in README.md.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

DIAG_DIR = Path(__file__).resolve().parent
ML_DIR = DIAG_DIR.parent
REPO_ROOT = ML_DIR.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"

# scripts/ carries plotter.load_psi, which data.py imports.
for _p in (str(SCRIPTS_DIR), str(ML_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config  # noqa: E402


def use_dataset(default: str) -> str:
    """Point config at a sweep: `CFD_DATASET` if set, else the one this script first ran on."""
    name = os.environ.get("CFD_DATASET", default)
    config.set_dataset(name)
    print(f"[diagnostic] {config.describe_dataset()}")
    return name


def dataset_dir(default: str) -> Path:
    """Sweep directory, for scripts that read raw files rather than going through config."""
    return Path(config.DATA_DIR) / "datasets" / os.environ.get("CFD_DATASET", default)
