"""Which external packages does each entry point actually require?

Run each import in its own interpreter, so one module's imports do not contaminate
the next. This is the evidence behind the dependency list in the slurm headers.
"""

import subprocess
import sys

PY = "/home/smikoyan/summer_internship/.venv/bin/python"
CWD = "/home/smikoyan/summer_internship/machine_learning"
ENV_PYTHONPATH = "/home/smikoyan/.cache/claude_scratch/brokenlibs"

WATCH = ("pandas", "torchvision", "tqdm", "matplotlib", "numpy",
         "PIL", "scipy", "sklearn", "seaborn")

PROBE = """
import sys
import {mod}
found = sorted(k for k in sys.modules if k in {watch!r})
print(",".join(found))
"""

import os

env = dict(os.environ, PYTHONPATH=ENV_PYTHONPATH)

print(f"{'entry point':<22} external packages loaded")
print("-" * 74)
for mod in ("torch", "cfd_resnet", "analyse_checkpoint", "diagnose_residuals",
            "create_cfd_dataset", "ml_plotter", "data", "plotter"):
    proc = subprocess.run(
        [PY, "-c", PROBE.format(mod=mod, watch=WATCH)],
        cwd=CWD, env=env, capture_output=True, text=True,
    )
    if proc.returncode != 0:
        tail = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "?"
        print(f"{mod:<22} FAILED: {tail}")
        continue
    loaded = proc.stdout.strip()
    print(f"{mod:<22} {loaded if loaded else '(none)'}")

print()
print("Note: pandas and torchvision are stubbed to raise ImportError for this run,")
print("so any entry point listing them would be a genuine hard requirement.")
