"""Two follow-ups: who imports pandas in create_cfd_dataset, and which parser is right."""

import sys
import time
import traceback

sys.path.insert(0, "/home/smikoyan/summer_internship/scripts")
sys.path.insert(0, "/home/smikoyan/summer_internship/machine_learning")

import numpy as np

PSI = "/home/smikoyan/cfd_data/datasets/dataset_spdpconv/re_2/double/psi_56.dat"


# ---------------------------------------------------------------- 1. who wants pandas?
class BlockPandas:
    """`kind` picks the failure mode: absent (ModuleNotFoundError) vs broken ABI."""

    def __init__(self, kind):
        self.kind = kind

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "pandas" or fullname.startswith("pandas."):
            exc = ModuleNotFoundError if self.kind == "absent" else ImportError
            raise exc(f"pandas blocked ({self.kind})", name="pandas")
        return None


def who_imports_pandas(kind):
    print(f"\n--- create_cfd_dataset with pandas {kind} " + "-" * 30)
    for mod in list(sys.modules):
        if mod.split(".")[0] in {
            "pandas", "plotter", "ml_plotter", "data", "create_cfd_dataset",
            "cfd_resnet", "torch", "torchvision", "config",
        }:
            del sys.modules[mod]

    sys.meta_path.insert(0, BlockPandas(kind))
    try:
        import create_cfd_dataset  # noqa: F401
        print("  imported OK")
    except Exception:
        tb = traceback.format_exc().splitlines()
        # Show the frames that name a file, so the importer chain is visible.
        for line in tb:
            if line.strip().startswith("File ") or "Error" in line:
                print("   ", line.strip())
    finally:
        sys.meta_path.pop(0)


# ------------------------------------------------------ 2. which float parser is right?
def parser_ground_truth():
    print("\n--- correctly-rounded check " + "-" * 40)
    import pandas as pd

    with open(PSI) as fh:
        lines = [ln.split("#", 1)[0] for ln in fh]
    lines = [ln for ln in lines if ln.strip()]

    # Python's float() is correctly rounded by definition -- the reference.
    truth = np.array([[float(v) for v in ln.replace(",", " ").split()] for ln in lines])

    via_loadtxt = np.loadtxt([ln.replace(",", " ") for ln in lines], dtype=float, ndmin=2)
    frame = pd.read_csv(PSI, sep=r"[\s,]+", header=None, engine="python", comment="#")
    via_pandas = frame.dropna(axis=1, how="all").dropna(axis=0, how="all").to_numpy(float)

    print(f"  np.loadtxt   == float(): {np.array_equal(truth, via_loadtxt)}")
    print(f"  pandas       == float(): {np.array_equal(truth, via_pandas)}")

    bad = np.argwhere(truth != via_loadtxt)
    if len(bad):
        i, j = bad[0]
        tok = lines[i].replace(",", " ").split()[j]
        print(f"  first divergent token: {tok}")
        print(f"    float()     = {truth[i, j]:.20e}  ({truth[i, j].hex()})")
        print(f"    np.loadtxt  = {via_loadtxt[i, j]:.20e}  ({via_loadtxt[i, j].hex()})")
        print(f"  -> {len(bad)} of {truth.size} values differ by 1 ulp")


def speed_of_each():
    print("\n--- parse speed, 1024^2 double " + "-" * 37)
    import pandas as pd

    def read_lines():
        with open(PSI) as fh:
            return [ln for ln in (l.split("#", 1)[0] for l in fh) if ln.strip()]

    def via_float():
        return np.array(
            [[float(v) for v in ln.replace(",", " ").split()] for ln in read_lines()]
        )

    def via_loadtxt():
        return np.loadtxt([ln.replace(",", " ") for ln in read_lines()],
                          dtype=float, ndmin=2)

    def via_pandas():
        frame = pd.read_csv(PSI, sep=r"[\s,]+", header=None, engine="python", comment="#")
        return frame.dropna(axis=1, how="all").dropna(axis=0, how="all").to_numpy(float)

    for name, fn in (("pandas (old)", via_pandas), ("np.loadtxt", via_loadtxt),
                     ("float() list", via_float)):
        best = min(_time(fn) for _ in range(3))
        print(f"  {name:<14} {best:6.3f} s")


def _time(fn):
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


if __name__ == "__main__":
    parser_ground_truth()
    speed_of_each()
    who_imports_pandas("absent")
    who_imports_pandas("broken")
