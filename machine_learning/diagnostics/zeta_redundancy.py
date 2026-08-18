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

RESULT, measured on dataset_snap8, 96 rotational pairs. THE RULE ABOVE SAYS GO AND IS
OVERRIDDEN. Both halves are recorded, because the verdict rests on the override.

  grid   n  r_sp/zet_sp      corr    resid  resid_bulk
    32  16   2.0945e-05   0.92209   0.3905      0.2594
    64  16   1.7337e-04   0.94486   0.3311      0.2173
   128  16   9.8000e-04   0.95713   0.2928      0.1772
   256  16   6.7584e-03   0.96395   0.2685      0.1465
   512  16   5.0826e-02   0.96692   0.2570      0.1368
  1024  16   1.1639e+00   0.73169   0.6654      0.6394

1. THE STATED RULE PASSES. corr never approaches 0.999 -- 0.92 to 0.97 up to 512^2 and
   0.73 at 1024^2 -- so zet_sp is NOT the field --laplacian fed. The NO-GO condition is
   not met at any grid, and the prior that motivated this script (corr > 0.999,
   r_sp/zet_sp ~ 1e-3, "skip it") is WRONG.

2. WHY IT DIFFERS IS UNFAVOURABLE, AND THAT IS THE VERDICT. Decompose:

       zet_sp        = lap_exact(psi_sp) - r_sp
       --laplacian   = lap_rep(psi_sp)          (replicate padding)

   so zet_sp differs from the tested plane by exactly two things, and BOTH have
   already been measured as inputs:
     - the `- r_sp` term, fed as --r-sp (job 14597201): +0.0478, CI [+0.0166,
       +0.0791], 2/15 folds better -- a real cost;
     - the exact Dirichlet ring against replicate padding -- never tested alone.
   A network given zet_sp gets essentially --laplacian plus --r-sp together. One was
   null, the other harmful.

3. WHICH DIFFERENCE DOMINATES SPLITS BY GRID.
   At 32^2-512^2 it is the BORDER: r_sp/zet_sp is 2e-5 to 5e-2, so zet_sp = lap_exact
   to 3-5 significant figures, yet corr is only 0.92-0.97. resid > resid_bulk
   throughout confirms the ring. At 32^2 that ring is 12% of the pixels and
   correlation is outlier-sensitive, which is enough to explain it.
   At 1024^2 it is NOT the border: resid 0.6654 against resid_bulk 0.6394, i.e. the
   disagreement is everywhere.

4. A SEPARATE FINDING AT 1024^2, worth more than the flag decision. r_sp is
   comparable to or larger than zet_sp there, across ALL 16 rotational runs -- not a
   few outliers, and not the windowsize bug (which hit 5):

       re      0.00  0.25  0.50  0.75  1.00  1.25  1.50  1.75
       ratio   0.50  2.97  1.77  3.42  0.82  0.37  2.47  0.55
       corr    0.89  0.35  0.53  0.31  0.79  0.92  0.40  0.87
       re      2.00  2.25  2.50  2.75  3.00  3.25  3.50  3.70
       ratio   0.23  0.57  0.24  0.66  0.49  0.36  0.71  2.47
       corr    0.95  0.87  0.95  0.84  0.89  0.93  0.82  0.40

   So a CONVERGED SP field at 1024^2 satisfies its own PDE only weakly: the residual
   is the same size as the vorticity. Physically consistent -- the SP tolerance is on
   the update, not the residual, and Jacobi's residual falls far more slowly at large
   N -- but it is not what "converged" suggests, and it is a different comparison from
   r_sp_content.py's (which measured r_sp against the float32 rounding floor).

VERDICT: DO NOT ADD --zeta-sp. The rule passes and is overridden on the decomposition
in 2: the plane's content beyond --laplacian is r_sp, already measured as a cost, plus
a boundary ring. If the boundary ring is worth isolating -- and 3 says it is the whole
story below 1024^2 -- the clean test is --laplacian REBUILT AGAINST THE EXACT HALO,
which moves one variable on a plane already measured, rather than this, which moves two.

A caveat on this script's own design: `unit()` normalises by RMS over the whole field
including the corrupted ring, so a border-inflated RMS rescales the entire plane and
leaves a bulk residual even where the shapes agree. corr is scale-invariant and is the
column to trust; resid/resid_bulk are directional, not absolute.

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
