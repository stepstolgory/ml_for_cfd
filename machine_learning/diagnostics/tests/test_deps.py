"""Which external packages does each entry point actually require?

Run each import in its own interpreter, so one module's imports do not contaminate
the next. This is the evidence behind the dependency list in the slurm headers.
"""

import os
import subprocess
import sys
import tempfile
import textwrap

# Repo-relative: this file is <repo>/machine_learning/diagnostics/tests/.
REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

PY = os.path.join(REPO, ".venv/bin/python")
CWD = os.path.join(REPO, "machine_learning")

# The shims are built here rather than pointed at a scratch directory. They used to
# live under ~/.cache, which is not in the repo and no longer exists -- so the run
# still "passed" while silently importing the REAL pandas, i.e. testing the opposite
# of what the output claims. Same trick as test_final.py: a package that is found and
# then raises, because torch._dynamo probes with find_spec and a raising finder breaks
# the probe instead of the import.
ENV_PYTHONPATH = tempfile.mkdtemp(prefix="brokenlibs_")
for _name, _msg in (
    ("pandas", "numpy.dtype size changed, may indicate binary incompatibility. "
               "Expected 96 from C header, got 88 from PyObject"),
    ("torchvision", "operator torchvision::nms does not exist (torch version mismatch)"),
):
    os.mkdir(os.path.join(ENV_PYTHONPATH, _name))
    with open(os.path.join(ENV_PYTHONPATH, _name, "__init__.py"), "w") as _fh:
        _fh.write(textwrap.dedent(f"""
            raise ImportError({_msg!r})
        """))

WATCH = ("pandas", "torchvision", "tqdm", "matplotlib", "numpy",
         "PIL", "scipy", "sklearn", "seaborn")

PROBE = """
import sys
import {mod}
found = sorted(k for k in sys.modules if k in {watch!r})
print(",".join(found))
"""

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
