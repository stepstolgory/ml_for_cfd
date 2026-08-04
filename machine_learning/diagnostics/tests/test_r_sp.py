#!/usr/bin/env python3
"""Verify the --r-sp input channel end to end.

r_sp = lap(psi_sp) - zet_sp is the SP field's PDE residual: the source term of
lap(c) = (zet_dp - zet_sp) - r_sp, whose solution is the correction. Unlike
--laplacian, which is only r_sp on irrotational runs, it needs the 2026-07-30
vorticity dump and an exact Dirichlet halo.

Builds a synthetic sweep that looks like solver output -- inputs.dat, psi_<n>.dat,
zet_<n>.dat -- runs the real scripts/dataset.py over it, then the real trainer, so
nothing here depends on a particular sweep being on the machine.

The seven things that can go wrong silently:

  1. the key parser. Geometry comes from the pair key rather than hardcoded
     constants, so that the channel survives a change of geometry (Level 3). A hole
     of width 0 is LEGITIMATE ("remove a hole") and must not be mistaken for a
     missing token -- absence is signalled by a token being absent, never by a value.
  2. the halo and the stencil, checked analytically rather than against the code
     they were ported from: a transcription wrong in both places passes an equality
     test but fails lap(x^2 + y^2) = 4.
  3. r_sp reaches the batch only when asked. A field appearing unconditionally would
     move in_channels for every existing run.
  4. it survives the transform unchanged, in float64. The residual lives at ~1e-7,
     so a silent float32 cast would pass every shape check and ruin the channel.
  5. in_ch goes 8 -> 9 and agrees with what the model is actually handed.
  6. a rotational pair with no zet dump ABORTS rather than substituting zeros -- a
     zero zet on a rotational run is a different equation, not an approximation.
  7. the abort happens at startup, not inside a DataLoader worker at epoch 1. On a
     12 h allocation the difference is minutes of GPU time.

Two of those are deliberate failure injections (6, 7), because a check that cannot
fail proves nothing.

Run from anywhere:
    ../../../.venv/bin/python test_r_sp.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
ROOT = os.path.dirname(ML_DIR)

RES = [-1.0, 2.0, 2.5, 3.0]  # one irrotational (zet == 0) plus three rotational
SCALE, SIDE = 1, 32

sys.path.insert(0, ML_DIR)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

failures: list[str] = []


def check(ok: bool, label: str, detail: str = "") -> None:
    print(
        f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  [{detail}]" if detail else "")
    )
    if not ok:
        failures.append(label)


def write_field(path: str, arr: np.ndarray) -> None:
    with open(path, "w") as fh:
        fh.write("# x increases left to right, y increases top to bottom\n")
        for row in arr:
            fh.write(",".join(f"{v:.17g}" for v in row) + "\n")


def build_sweep(sweep_dir: str, with_zet: bool) -> None:
    """One SP and one DP run per Re. `with_zet` off reproduces a pre-2026-07-30 sweep."""
    if os.path.isdir(sweep_dir):
        shutil.rmtree(sweep_dir)
    rng = np.random.RandomState(0)
    rows, nrun = [], 0
    for re in RES:
        for prec, bits in (("double", 64), ("single", 32)):
            nrun += 1
            outdir = os.path.join(sweep_dir, f"re_{re:g}", prec)
            os.makedirs(outdir, exist_ok=True)
            base = np.outer(np.linspace(0, 1, SIDE), np.linspace(0, 1, SIDE)) * 100.0
            psi = base if prec == "double" else base + 1e-6 * rng.randn(SIDE, SIDE)
            write_field(os.path.join(outdir, f"psi_{nrun}.dat"), psi)
            # The solver dumps zet for rotational runs only: Re = -1 has zet == 0
            # identically and nothing to write.
            if re >= 0 and with_zet:
                write_field(
                    os.path.join(outdir, f"zet_{nrun}.dat"),
                    rng.randn(SIDE, SIDE) * 0.01,
                )
            rows.append(
                f"{nrun},{bits},32,5,15,5,10,{re:g},1.0,30000,{SCALE},"
                f"1e-{'11' if prec == 'double' else '8'},0.5,"
                f"{'9.9e-12' if prec == 'double' else '1.0e-8'},T"
            )
    with open(os.path.join(sweep_dir, "inputs.dat"), "w") as fh:
        fh.write("# synthetic sweep for test_r_sp.py\n")
        fh.write(
            "run_number,precision,n_ranks,r_width,r_loc,b_width,b_loc,re,"
            "v_infill,numiter,scale,tol,time,error,converged\n"
        )
        fh.write("\n".join(rows) + "\n")


def run_dataset(*argv: str) -> str:
    out = subprocess.run(
        [sys.executable, os.path.join(ROOT, "scripts", "dataset.py"), *argv],
        capture_output=True,
        text=True,
        cwd=os.path.join(ROOT, "scripts"),
    )
    if out.returncode != 0:
        print(out.stdout)
        print(out.stderr, file=sys.stderr)
        raise SystemExit(f"dataset.py {' '.join(argv)} failed")
    return out.stdout


def main() -> int:
    import torch

    sweep = "_rsptest"
    nozet = "_rsptest_nozet"
    dirs = {n: os.path.join(ROOT, "data", "datasets", n) for n in (sweep, nozet)}

    print(f"building synthetic sweeps in {os.path.dirname(dirs[sweep])}")
    build_sweep(dirs[sweep], with_zet=True)
    build_sweep(dirs[nozet], with_zet=False)
    run_dataset("index", os.path.join(dirs[sweep], "inputs.dat"))
    run_dataset("index", os.path.join(dirs[nozet], "inputs.dat"))

    os.environ["CFD_DATASET"] = sweep
    import config

    config.set_dataset(sweep)

    from cfd_resnet import CorrectionResNet, DEFAULT_DILATIONS, build_loader, make_input
    from create_cfd_dataset import create_dataset, identity
    from data import geometry_from_key, lap5, pairs_from_index, psi_halo

    # ---------------------------------------------------------------- 1. the key
    print("\n[1] geometry_from_key: absence is a missing token, not a zero value")
    g = geometry_from_key("nr32_s1_re-1_rw5_rl15_bw5_bl10")
    check(
        g == {"rw": 5, "rl": 15, "bw": 5, "bl": 10, "vi": 1.0},
        "the real key format parses",
        str(g),
    )
    check(
        all(isinstance(g[k], int) for k in ("rw", "rl", "bw", "bl"))
        and isinstance(g["vi"], float),
        "ints where psi_halo indexes, float for v_infill",
    )
    check(
        geometry_from_key("nr32_s1_re-1_rw5_rl15_bw5_bl10_vi0.5")["vi"] == 0.5,
        "explicit v_infill token is read",
    )
    # A removed hole is the Level 3 transfer geometry. This is the case a guard on
    # the VALUE would reject, which is why the guard is on presence.
    check(
        geometry_from_key("nr32_s1_re-1_rw0_rl15_bw5_bl10")["rw"] == 0,
        "a hole of width 0 is accepted, not treated as missing",
    )
    try:
        geometry_from_key("nr32_s1_re-1_rw5_rl15_bw5")
        check(False, "a missing token raises")
    except ValueError as e:
        check("bl" in str(e), "a missing token raises, naming it", str(e)[:60])

    # ------------------------------------------------------- 2. halo and stencil
    print("\n[2] psi_halo / lap5, checked analytically")
    ys, xs = np.mgrid[0:8, 0:8].astype(np.float64)
    check(
        np.array_equal(np.unique(lap5(xs**2 + ys**2)), [4.0]),
        "lap5(x^2 + y^2) == 4 exactly (h = 1, no 1/h^2 factor)",
    )
    check(np.abs(lap5(3.0 * xs + 2.0 * ys)).max() == 0.0, "lap5(linear) == 0")

    field = np.ones((SIDE, SIDE))
    geom = geometry_from_key("nr32_s1_re-1_rw5_rl15_bw5_bl10")
    padded = psi_halo(field, SCALE, geom)
    check(padded.shape == (SIDE + 2, SIDE + 2), "halo is (n+2, m+2)", str(padded.shape))
    check(np.array_equal(padded[1:-1, 1:-1], field), "interior is preserved exactly")
    check((padded[0, :] != 0).any(), "the floor ring is populated, not left at zero")
    check(
        lap5(padded).shape == field.shape,
        "lap5(psi_halo(f)) lines up with zet, which is interior-only",
    )
    # bw = 0 removes the floor hole; slope_b divides by it, so this must not raise.
    psi_halo(field, SCALE, {**geom, "bw": 0})
    check(True, "a removed floor hole (bw = 0) does not divide by zero")

    # ------------------------------------------------------ 3-4. reaching the batch
    print("\n[3] the plane reaches the batch only when asked, unaltered")
    pairs = [p for p in pairs_from_index() if p.both_converged]
    rot = next(p for p in pairs if p.re >= 0)
    irr = next(p for p in pairs if p.re < 0)

    off = create_dataset(identity, dim=None, pairs=[rot], want_r_sp=False)[0]
    check("r_sp" not in off, "absent with the flag off", f"keys={sorted(off)}")

    ds = create_dataset(identity, dim=None, pairs=[rot, irr], want_r_sp=True)
    for i, p in enumerate((rot, irr)):
        it = ds[i]
        a, b = it["r_sp"], it["psi_sp"]
        check(
            a.shape == b.shape and a.dtype == b.dtype == torch.float64,
            f"re={p.re:g}: shape and float64 match psi_sp",
            f"{tuple(a.shape)} {a.dtype}",
        )
        check(
            np.array_equal(a.squeeze(0).numpy(), p.load_r_sp()),
            f"re={p.re:g}: value survives the transform bit for bit",
        )
    # On the irrotational pair zet == 0, so r_sp is exactly the bare Laplacian.
    check(
        np.array_equal(
            irr.load_r_sp(),
            lap5(psi_halo(irr.load()[0], irr.scale, geometry_from_key(irr.key))),
        ),
        "irrotational r_sp is lap(psi_sp) with zet taken as an exact zero",
    )

    # --------------------------------------------------------------- 5. in_ch
    print("\n[4] in_ch tracks the plane and matches what the model is handed")
    from types import SimpleNamespace

    base = dict(
        size_mode="fcn",
        batch_size=2,
        num_workers=0,
        seed=42,
        use_velocity=True,
        use_coords=True,
        use_params=True,
        use_convergence=False,
        depth=6,
        width=8,
        padding_mode="replicate",
    )
    rp_stats = (torch.zeros(3, dtype=torch.float32), torch.ones(3, dtype=torch.float32))
    for label, extra, want in (("off", {}, 8), ("--r-sp", {"use_r_sp": True}, 9)):
        args = SimpleNamespace(**base, **extra)
        batch = next(iter(build_loader(pairs, args, shuffle=False)))
        x = make_input(batch, torch.device("cpu"), torch.float32, args, rp_stats)
        dil = tuple(
            DEFAULT_DILATIONS[i % len(DEFAULT_DILATIONS)] for i in range(args.depth)
        )
        model = CorrectionResNet(want, args.width, dil, args.padding_mode)
        shape_hat, _ = model(x)  # raises on a channel-count mismatch
        check(
            x.shape[1] == want and shape_hat.shape[-2:] == x.shape[-2:],
            f"{label}: in_ch == {want} and the model accepts it",
            f"got {x.shape[1]}",
        )

    # ------------------------------------------- 6-7. the two failure injections
    print("\n[5] injections: a sweep with no vorticity must abort, and abort early")
    config.set_dataset(nozet)
    bad = next(p for p in pairs_from_index() if p.both_converged and p.re >= 0)
    try:
        bad.load_r_sp()
        check(False, "rotational pair with no zet raises rather than zero-filling")
    except FileNotFoundError as e:
        check(
            "no vorticity dump" in str(e),
            "rotational pair with no zet raises rather than zero-filling",
        )

    # ...and the trainer refuses BEFORE building loaders, so it costs seconds.
    env = {**os.environ, "CFD_DATASET": nozet}
    out = subprocess.run(
        [
            sys.executable,
            os.path.join(ML_DIR, "cfd_resnet.py"),
            "--dataset",
            nozet,
            "--size-mode",
            "fcn",
            "--width",
            "8",
            "--epochs",
            "1",
            "--num-workers",
            "0",
            "--r-sp",
            "--out-dir",
            os.path.join(HERE, "_rsp_out"),
        ],
        capture_output=True,
        text=True,
        cwd=ML_DIR,
        env=env,
    )
    combined = out.stdout + out.stderr
    check(
        out.returncode != 0 and "--r-sp needs a vorticity dump" in combined,
        "the trainer aborts with a named message",
    )
    check(
        "Traceback" not in combined,
        "and does so cleanly, not as a worker traceback",
        "startup guard, not epoch 1",
    )

    # p.re < 0 is exempt by construction, so the guard must not fire on zet-less
    # irrotational rows in an otherwise complete sweep.
    config.set_dataset(sweep)
    check(
        all(
            p.load_r_sp().shape == (SIDE, SIDE)
            for p in pairs_from_index()
            if p.both_converged
        ),
        "every pair in a complete sweep still forms r_sp",
    )

    for d in dirs.values():
        shutil.rmtree(d, ignore_errors=True)
    shutil.rmtree(os.path.join(HERE, "_rsp_out"), ignore_errors=True)

    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
