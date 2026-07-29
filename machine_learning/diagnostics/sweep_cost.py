import collections
import csv

import _paths  # noqa: F401  -- repo-relative sys.path, CFD_DATASET override

path = str(_paths.dataset_dir("dataset_converged") / "dataset_index.csv")
lines = [l.split("#", 1)[0] for l in open(path)]
rows = list(csv.DictReader([l for l in lines if l.strip()]))

st = sum(float(r["single_time"]) for r in rows)
dt = sum(float(r["double_time"]) for r in rows)
print(f"{len(rows)} pairs")
print(f"  single {st / 3600:7.2f} h   double {dt / 3600:7.2f} h   total {(st + dt) / 3600:7.2f} h")
print(f"  n_ranks (first row): {rows[0]['n_ranks']}")

per = collections.defaultdict(float)
cnt = collections.Counter()
for r in rows:
    g = int(r["grid_nx"])
    per[g] += float(r["single_time"]) + float(r["double_time"])
    cnt[g] += 1
print("\n  per grid (sum of single+double wall time):")
for g in sorted(per):
    print(f"    {g:5d}: {per[g] / 3600:7.2f} h over {cnt[g]} pairs")

it = sum(int(r["single_iters"]) for r in rows)
print(f"\n  total SP iterations across the sweep: {it:,}")
