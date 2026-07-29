import collections
import csv
import subprocess

import _paths  # noqa: F401  -- repo-relative sys.path, CFD_DATASET override

REPO = str(_paths.REPO_ROOT)
path = str(_paths.dataset_dir("dataset_converged") / "inputs.dat")
rows = list(csv.DictReader([l for l in open(path) if not l.startswith("#")]))

by_scale = collections.defaultdict(set)
for r in rows:
    by_scale[int(r["scale"])].add(float(r["v_infill"]))
print("v_infill values recorded in dataset_converged, by scale:")
for s in sorted(by_scale):
    print(f"  scale {s:>2} (grid {32 * s:>4}): {sorted(by_scale[s])}")

print("\nall distinct v_infill in the dataset:", sorted({float(r['v_infill']) for r in rows}))

print("\nHistory of the default in F-SER/cfd_ser.f90:")
log = subprocess.run(
    ["git", "-C", REPO, "log", "--format=%h %ad %s",
     "--date=short", "--", "F-SER/cfd_ser.f90"],
    capture_output=True, text=True).stdout.strip().split("\n")
for line in log[:8]:
    sha = line.split()[0]
    src = subprocess.run(
        ["git", "-C", REPO, "show",
         f"{sha}:F-SER/cfd_ser.f90"], capture_output=True, text=True).stdout
    val = [l.strip() for l in src.splitlines() if "v_infill =" in l and "::" in l]
    print(f"  {line[:60]:<60} {val[0] if val else '(absent)'}")

print("\nCLI flag that sets it:")
src = open(REPO + "/F-SER/cfd_ser.f90").read().splitlines()
for i, l in enumerate(src):
    if "v_infill" in l and ("case" in src[max(0, i - 2)] or "case" in src[max(0, i - 3)]):
        for j in range(max(0, i - 3), i + 1):
            print(f"  {j + 1}: {src[j].rstrip()}")
        break
