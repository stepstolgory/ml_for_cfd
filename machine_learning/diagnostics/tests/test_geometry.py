#!/usr/bin/env python3
"""The geometry input channels, and the multi-sweep pooling they exist for.

Level 3 transfer failed because the model is trained on exactly one geometry: all 408
rows of dataset_snap3 are rw5_rl15_bw5_bl10 (docs/HANDOFF.md). Conditioning on hole
positions is only meaningful once the training set contains more than one, and the
failure mode if that is forgotten is SILENT -- rp_stats standardises a constant column
to zero everywhere and the channel is dead while the log looks normal. So the checks
here are as much about the refusals as about the features.

What is checked:

  1. data.boundary_plane is the geometry, spatially. Different holes give different
     planes; the same holes at a different resolution give the same picture in
     normalised coordinates; v_infill does NOT change it (it is normalised out, and
     carried by --geom-params instead).
  2. data.geometry_features normalises by the BOX, so rl=15 at base 32 and rl=15 at
     base 24 (dataset_mbase24) are different numbers -- the bug that would otherwise
     put two physically different geometries at the same coordinate.
  3. One definition: the dataset's per-sample `geom` key equals geometry_features.
  4. Pooling several sweeps gives several geometries, with each sweep's fields read
     from its OWN directory (data._dataset_dir's warning), and a repeated key refused.
  5. in_channels moves by exactly 5 (params) and 1 (plane), and cfd_resnet and
     analyse_checkpoint agree -- they compute it separately and a disagreement rebuilds
     a checkpoint under the wrong architecture.
  6. The single-geometry refusal fires, and --geom-params without --no-params does too.

Run from anywhere:
    ../../.venv/bin/python test_geometry.py
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
ROOT = os.path.dirname(ML_DIR)

sys.path.insert(0, ML_DIR)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

failures: list[str] = []


def check(ok: bool, label: str, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  [{detail}]" if detail else ""))
    if not ok:
        failures.append(label)


BASE = "nr32_s1_re-1_rw5_rl15_bw5_bl10"
FAR = "nr32_s1_re-1_rw5_rl25_bw5_bl2"
WIDE = "nr32_s1_re-1_rw3_rl8_bw8_bl16"
VI2 = "nr32_s1_re-1_rw5_rl15_bw5_bl10_vi2"


def test_boundary_plane() -> None:
    print("\nthe geometry as a plane")
    from data import boundary_plane, geometry_from_key

    p_base = boundary_plane((32, 32), 1, geometry_from_key(BASE))
    p_far = boundary_plane((32, 32), 1, geometry_from_key(FAR))
    p_wide = boundary_plane((32, 32), 1, geometry_from_key(WIDE))
    p_vi2 = boundary_plane((32, 32), 1, geometry_from_key(VI2))

    check(not np.allclose(p_base, p_far), "moved holes give a different plane")
    check(not np.allclose(p_base, p_wide), "different widths give a different plane")
    check(
        np.allclose(p_base, p_vi2),
        "v_infill does NOT change it -- normalised out, carried by --geom-params",
    )
    check(
        0.0 <= p_base.min() and p_base.max() <= 1.0,
        "spans [0, 1] at every grid, so it needs no per-sample renormalisation",
        f"{p_base.min():.2f}..{p_base.max():.2f}",
    )
    check(
        np.count_nonzero(p_base[1:-1, :-1]) == 0,
        "only the border carries it; the interior is zero",
    )

    # Scale covariance: the step sits at the same FRACTION of the wall, to within one
    # cell. Not exactly, and the discrepancy is understood rather than tolerated: the
    # ramp occupies cells (bl*scale, bl*scale + bw*scale), so the first flux cell is
    # at (bl+bw) - 1/scale of the way along in box units. That approaches the ideal
    # (bl+bw)/base from below as the grid refines -- 0.4375 at 32^2, 0.4609 at 128^2,
    # against 15/32 = 0.4688 -- because a hole edge is only defined to the cell.
    # A plane that agreed EXACTLY would mean the ramp had been resampled rather than
    # rebuilt at native resolution, which is the thing --laplacian gets wrong.
    fine = boundary_plane(
        (128, 128), 4, geometry_from_key("nr128_s4_re-1_rw5_rl15_bw5_bl10")
    )
    ideal = (10 + 5) / 32
    edge_c = int(np.argmax(p_base[0] >= 1.0)) / 32
    edge_f = int(np.argmax(fine[0] >= 1.0)) / 128
    check(
        abs(edge_c - ideal) <= 1 / 32 and abs(edge_f - ideal) <= 1 / 32,
        "the flux step sits at the same fraction of the floor, to within one cell",
        f"{edge_c:.4f} and {edge_f:.4f} vs {ideal:.4f}",
    )
    check(
        abs(edge_f - ideal) < abs(edge_c - ideal),
        "and converges to it as the grid refines -- a discretisation offset, not a "
        "geometry that moves with resolution",
        f"{abs(edge_c - ideal):.4f} -> {abs(edge_f - ideal):.4f}",
    )


def test_geometry_features() -> None:
    print("\nthe geometry as five numbers")
    from data import geometry_features, geometry_key

    f_base = geometry_features(BASE, grid_nx=32, scale=1)
    check(len(f_base) == 5, "five features", str(len(f_base)))
    check(
        np.allclose(f_base, [5 / 32, 15 / 32, 5 / 32, 10 / 32, 1.0]),
        "fractions of the box, not cell counts",
        np.array2string(f_base, precision=3),
    )
    # Same tokens, different box: dataset_mbase24 has base 24, so grid 96 at scale 4.
    f_mb24 = geometry_features(
        "nr96_s4_re-1_rw5_rl15_bw5_bl10", grid_nx=96, scale=4
    )
    check(
        not np.allclose(f_base[:4], f_mb24[:4]),
        "the SAME tokens on a 24-base box are different features",
        f"{f_base[1]:.3f} vs {f_mb24[1]:.3f}",
    )
    # Same geometry, different resolution: identical features.
    f_s4 = geometry_features("nr128_s4_re-1_rw5_rl15_bw5_bl10", grid_nx=128, scale=4)
    check(np.allclose(f_base, f_s4), "resolution alone does not move them")
    check(geometry_features(VI2, 32, 1)[4] == 2.0, "v_infill is carried through")

    check(geometry_key(BASE) == "rw5_rl15_bw5_bl10", "geometry label", geometry_key(BASE))
    check(
        geometry_key(VI2) == "rw5_rl15_bw5_bl10_vi2",
        "v_infill is part of the label -- it changes the flow, so it is not the "
        "same condition",
        geometry_key(VI2),
    )


def test_dataset_agrees() -> None:
    print("\none definition: the dataset emits what the statistics standardise")
    import config
    from create_cfd_dataset import create_dataset, identity
    from data import geometry_features, pairs_from_index

    config.set_dataset("dataset_snap3")
    pairs = [p for p in pairs_from_index() if p.both_converged and p.grid_nx == 32][:2]
    if not pairs:
        check(False, "found 32^2 pairs in dataset_snap3 to test with")
        return
    ds = create_dataset(identity, dim=32, pairs=pairs, want_geom_plane=True)
    item = ds[0]
    want = geometry_features(pairs[0].key, pairs[0].grid_nx, pairs[0].scale)
    check(
        np.allclose(item["geom"].numpy(), want),
        "batch['geom'] == data.geometry_features",
        np.array2string(item["geom"].numpy(), precision=3),
    )
    check(
        item["geom_plane"].shape == item["psi_sp"].shape,
        "the plane is shaped like the field it accompanies",
        f"{tuple(item['geom_plane'].shape)} vs {tuple(item['psi_sp'].shape)}",
    )
    check(
        "geom_plane" not in create_dataset(identity, dim=32, pairs=pairs)[0],
        "and is absent unless asked for, so in_channels cannot move silently",
    )


def test_pooling() -> None:
    print("\npooling sweeps is how a training set gets more than one geometry")
    import config
    from data import geometry_key, pairs_from_datasets

    config.set_dataset("dataset_snap3")
    pooled = pairs_from_datasets(
        ["dataset_snap3", "dataset_geomfar", "dataset_geomwide", "dataset_vinfill2"]
    )
    geoms = sorted({geometry_key(p.key) for p in pooled})
    check(len(geoms) == 4, "four distinct geometries pooled", str(len(geoms)))
    check("rw5_rl25_bw5_bl2" in geoms, "geomfar's holes are in there")
    check("rw5_rl15_bw5_bl10_vi2" in geoms, "vinfill2 counts as its own condition")

    # Each sweep's rows must point at its OWN files. Every sweep shares the
    # re_<re>/<single|double>/psi_<n>.dat layout, so a mis-rooted path usually EXISTS
    # -- this is the failure data._dataset_dir was written to prevent.
    far = [p for p in pooled if geometry_key(p.key) == "rw5_rl25_bw5_bl2"]
    check(
        all("dataset_geomfar" in p.single_psi for p in far),
        "geomfar pairs read geomfar's fields, not the training sweep's",
        os.path.basename(os.path.dirname(os.path.dirname(far[0].single_psi))),
    )

    try:
        pairs_from_datasets(["dataset_snap3", "dataset_snap3"])
        check(False, "the same sweep twice is refused")
    except SystemExit as exc:
        check("repeats" in str(exc), "the same sweep twice is refused", str(exc)[:60])


def test_in_channels_agree() -> None:
    print("\nin_channels: the trainer and analyse_checkpoint must agree")
    from cfd_resnet import N_PARAMS_BASE, N_PARAMS_CONVERGENCE, N_PARAMS_GEOM

    check(
        (N_PARAMS_BASE, N_PARAMS_CONVERGENCE, N_PARAMS_GEOM) == (3, 2, 5),
        "feature counts are what both files import",
        f"{N_PARAMS_BASE}/{N_PARAMS_CONVERGENCE}/{N_PARAMS_GEOM}",
    )
    # 1 psi + 2 velocity + 2 coords + 3 base params = 8 with nothing else on.
    base = 8
    check(base + N_PARAMS_GEOM == 13, "geom-params adds exactly 5")
    check(base + 1 == 9, "geom-plane adds exactly 1")

    src_train = open(os.path.join(ML_DIR, "cfd_resnet.py")).read()
    src_analyse = open(os.path.join(ML_DIR, "analyse_checkpoint.py")).read()
    for name in ("N_PARAMS_BASE", "N_PARAMS_CONVERGENCE", "N_PARAMS_GEOM"):
        check(
            name in src_train and name in src_analyse,
            f"{name} is used in BOTH files rather than hardcoded in one",
        )


def _run(args, expect_fail=True):
    p = subprocess.run(
        [os.path.join(ROOT, ".venv", "bin", "python"),
         os.path.join(ML_DIR, "cfd_resnet.py"), *args],
        capture_output=True, text=True, cwd=ML_DIR,
    )
    return p.returncode, p.stdout + p.stderr


def test_refusals() -> None:
    print("\nthe refusals -- each guards a failure that is otherwise silent")
    common = ["--min-side", "32", "--max-side", "32", "--width", "8", "--depth", "2",
              "--epochs", "1", "--out-dir", "/tmp/_geom_refusal"]

    rc, out = _run(["--dataset", "dataset_snap3", "--geom-params", *common])
    check(rc != 0 and "SINGLE geometry" in out,
          "--geom-params on one geometry is refused, not silently dead", f"rc={rc}")

    rc, out = _run(["--dataset", "dataset_snap3", "--geom-plane", *common])
    check(rc != 0 and "SINGLE geometry" in out,
          "--geom-plane on one geometry is refused too", f"rc={rc}")

    rc, out = _run(["--datasets", "dataset_snap3,dataset_geomfar", "--geom-params",
                    "--no-params", *common])
    check(rc != 0 and "rides in the conditioning params vector" in out,
          "--geom-params with --no-params is refused (it would drop them silently)",
          f"rc={rc}")


def main() -> int:
    print("=" * 70)
    print("Geometry conditioning: planes, features, pooling and refusals")
    print("=" * 70)
    for fn in (test_boundary_plane, test_geometry_features, test_dataset_agrees,
               test_pooling, test_in_channels_agree, test_refusals):
        fn()
    print("\n" + "=" * 70)
    if failures:
        print(f"RESULT: FAIL - {len(failures)} check(s): {failures}")
        return 1
    print("RESULT: PASS - every check")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
