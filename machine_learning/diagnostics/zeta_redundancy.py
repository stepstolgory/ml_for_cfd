#!/usr/bin/env python3
"""Is a `zeta_sp` input plane new information, or `--laplacian` with a tidier border?

Decides whether to spend a 15-fold allocation on `--zeta-sp`. It costs an afternoon and
the alternative costs a GPU campaign, so it runs first.

THE DECISION, WRITTEN BEFORE THE NUMBERS.

At the solver's fixed point lap(psi) = zet (F-MPI/jacobi_mpi.f90:25-27), so the SP
field's residual r_sp = lap(psi_sp) - zet_sp is exactly the deviation from that, and

    zet_sp = lap(psi_sp) - r_sp

The SP runs converged to ~1e-8, so r_sp ought to be small next to zet_sp -- which would
make a zeta_sp plane very nearly the lap(psi_sp) plane that `--laplacian` already feeds.
That was measured at +0.0125, CI [-0.004, +0.030], NOT SEPARATED against a paired noise
floor of 0.019. Re-running the same input under a new name would buy nothing.

But "the laplacian" is two different fields here, and the gap between them is the whole
question:

  lap_exact   lap5(psi_halo(psi_sp)), against the EXACT Dirichlet boundary ring
              reconstructed from the run's own geometry. This is what data.load_r_sp
              builds, so zet_sp = lap_exact - r_sp holds by construction.
  lap_rep     cfd_resnet._laplacian, which pads REPLICATE. This is the field
              `--laplacian` actually put in front of the network.

They differ on the first ring -- where the inlet/outlet flux enters. make_input's own
comment on `--r-sp` claims that as one of three advantages over `--laplacian`, and that
claim has never been measured. This script measures it.

  NO-GO   corr > ~0.999 and r/zet ~ 1e-3. zeta_sp is the --laplacian plane with a
          tidier edge, --laplacian is closed at no effect, and the run is a re-run.
  GO      corr materially below 1 at the large grids. The plane the network was
          actually handed was corrupted at the border badly enough that the exact
          vorticity is a genuinely different input -- which would also retroactively
          explain part of why --laplacian did nothing.

Read `resid` against `resid_bulk`. If the difference is confined to the boundary ring
the two separate sharply, and that IS the mechanism above rather than a coincidence. If
they are similar, the planes differ everywhere and the border is not the story.

`_laplacian` is imported from cfd_resnet rather than re-typed. A second copy of a
4-line stencil is exactly the transcription this project has been bitten by before: a
version wrong in both places passes every equality test between them.

Rotational pairs only (re >= 0). On the irrotational runs zet is identically zero, so
rms(zet_sp) = 0 and every column here divides by it. Worth stating separately for the
flag design, though: on those 6 pairs a zeta_sp plane is an all-zero channel after RMS
normalisation, which is a constant input, not a feature. `--laplacian` does not have
that problem, so it is one more asymmetry between the two.

RESULT: not yet recorded -- this script has not been run. Fill in the per-grid spread
and the verdict here, as r_sp_content.py and dzet_content.py do, so the decision is
readable without re-running anything.

Run:
    CFD_DATASET=dataset_snap8 ../../.venv/bin/python zeta_redundancy.py
"""

from __future__ import annotations

import numpy as np
import torch

import _paths  # noqa: F401  -- repo-relative sys.path, CFD_DATASET override

_paths.use_dataset("dataset_snap8")

# Imported AFTER use_dataset: cfd_resnet pulls in config and create_cfd_dataset, and the
# dataset choice above must already be in place when it does. Importing it does not run
# main() -- that is behind the usual __main__ guard.
from cfd_resnet import _laplacian  # noqa: E402
from data import Pair, pairs_from_index  # noqa: E402


def rms(a: np.ndarray) -> float:
    return float(np.sqrt((a**2).mean()))


def unit(a: np.ndarray) -> np.ndarray:
    """RMS-normalised, exactly as make_input feeds every physics plane."""
    return a / (rms(a) + 1e-30)


def lap_replicate(psi: np.ndarray) -> np.ndarray:
    """cfd_resnet._laplacian on a single 2-D field -- the plane --laplacian fed."""
    t = torch.from_numpy(np.ascontiguousarray(psi, dtype=np.float64))
    return _laplacian(t.view(1, 1, *psi.shape)).numpy()[0, 0]


pairs: list[Pair] = [p for p in pairs_from_index() if p.both_converged and p.re >= 0.0]

print(f"{len(pairs)} converged rotational pairs\n")
print(
    f"{'grid':>6} {'n':>3} {'r_sp/zet_sp':>12} {'corr':>9} {'resid':>8} "
    f"{'resid_bulk':>11}"
)

rows: dict[int, list[tuple[float, float, float, float]]] = {}
for p in sorted(pairs, key=lambda q: (q.grid_nx, q.re)):
    sp, _dp, _c = p.load()
    zs, _zd = p.load_zet()
    r = p.load_r_sp()  # lap_exact(psi_sp) - zet_sp, by construction

    # Compared as the model would see them: both planes RMS-normalised per sample.
    a = unit(zs)
    b = unit(lap_replicate(sp))

    rows.setdefault(p.grid_nx, []).append(
        (
            rms(r) / (rms(zs) + 1e-300),
            float(np.corrcoef(a.ravel(), b.ravel())[0, 1]),
            rms(a - b),
            rms(a[1:-1, 1:-1] - b[1:-1, 1:-1]),
        )
    )

for g in sorted(rows):
    v = np.array(rows[g])
    ratio, corr, resid, resid_bulk = v.mean(0)
    print(
        f"{g:>6} {len(v):>3} {ratio:>12.4e} {corr:>9.5f} {resid:>8.4f} "
        f"{resid_bulk:>11.4f}"
    )

print(
    "\nEach row is one grid, averaged over the Re values at that grid; n is how many.\n"
    "\nr_sp/zet_sp  rms(r_sp) / rms(zet_sp). How much of the vorticity is NOT the exact\n"
    "             Laplacian of psi_sp. Small means zet_sp = lap_exact(psi_sp) to that\n"
    "             relative accuracy, i.e. the SP run is converged and the two fields\n"
    "             carry the same information up to this fraction.\n"
    "corr         correlation between the RMS-normalised zet_sp plane and the\n"
    "             RMS-normalised cfd_resnet._laplacian(psi_sp) plane -- the one\n"
    "             --laplacian actually fed. THIS IS THE GO/NO-GO. Above ~0.999 the two\n"
    "             inputs are the same field and --laplacian's null result carries over.\n"
    "resid        rms(a - b) for those two unit-RMS planes. 0 = identical; two\n"
    "             uncorrelated unit-RMS fields would give about sqrt(2) = 1.414.\n"
    "resid_bulk   the same with the outer ring dropped. The 5-point stencil only sees\n"
    "             replicate padding in the first ring, so resid >> resid_bulk means the\n"
    "             disagreement IS the boundary -- which is make_input's stated reason\n"
    "             for preferring the exact halo, measured here for the first time.\n"
    "\nIf corr says NO-GO, the honest conclusion is that --zeta-sp and --laplacian are one\n"
    "experiment, already run, and the allocation is better spent elsewhere.\n"
)
