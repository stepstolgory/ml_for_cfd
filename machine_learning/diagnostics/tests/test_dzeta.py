from __future__ import annotations

import os
import shutil
import subprocess
import sys

import numpy as np


HERE = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
ROOT = os.path.dirname(ML_DIR)

RES = [2.0, 2.5, 3.0]  # three rotational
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

    sweep = "_zetatest"
    dir = os.path.join(ROOT, "data", "datasets", sweep)
    print(f"building synthetic sweeps in {os.path.dirname(dir)}")

    build_sweep(dir, with_zet=True)
    run_dataset("index", os.path.join(dir, "inputs.dat"))

    os.environ["CFD_DATASET"] = sweep
    import config

    config.set_dataset(sweep)

    from cfd_resnet import (
        CorrectionResNet,
        DEFAULT_DILATIONS,
        build_loader,
        make_input,
        make_target,
    )
    from create_cfd_dataset import create_dataset, identity
    from data import geometry_from_key, lap5, pairs_from_index, psi_halo, Pair

    # --------------------------------------------------------------- 1. Zeta reaches the batch
    print("\n[1] the planes reach the batch only when asked, unaltered")
    pairs = [p for p in pairs_from_index() if p.both_converged]
    rot = [p for p in pairs if p.re >= 0]

    off = create_dataset(identity, dim=None, pairs=rot, want_zeta=False)[0]
    check(
        "zeta_sp" not in off and "zeta_dp" not in off,
        "absent with the flag off",
        f"keys={sorted(off)}",
    )

    ds = create_dataset(identity, dim=None, pairs=rot, want_zeta=True, want_r_sp=False)
    for i, p in enumerate(rot):
        it = ds[i]
        a, b, c = it["zeta_sp"], it["zeta_dp"], it["psi_sp"]
        check(
            a.shape == b.shape == c.shape
            and a.dtype == b.dtype == c.dtype == torch.float64,
            f"re={p.re:g}: shape and float64 match psi_sp",
            f"{tuple(a.shape)} {a.dtype}",
        )
        check(
            np.array_equal(
                np.array([a.squeeze(0).numpy(), b.squeeze(0).numpy()]),
                np.array(p.load_zet()),
            ),
            f"re={p.re:g}: value survives the transform bit for bit",
        )

    # --------------------------------------------------------------- 2. R_sp is passed even without --r-sp
    print(
        "\n[2] r_sp reaches the batch only when target dzeta is set even if --r-sp is off (--r-sp on is already tested)"
    )

    check("r_sp" not in off, "absent with the flag off", f"keys={sorted(off)}")
    for i, p in enumerate(rot):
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

    print("\n[3] in_ch tracks the extra planes and matches what the model is handed")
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
        padding_mode="zeros",
    )
    rp_stats = (torch.zeros(3, dtype=torch.float32), torch.ones(3, dtype=torch.float32))
    for label, extra, want in (
        ("off", {}, 8),
        ("--target dzeta", {"target": "dzeta"}, 9),
    ):
        args = SimpleNamespace(**base, **extra)
        batch = next(iter(build_loader(pairs, args, shuffle=False)))
        x = make_input(batch, torch.device("cpu"), torch.float32, args, rp_stats)
        dil = tuple(
            DEFAULT_DILATIONS[i % len(DEFAULT_DILATIONS)] for i in range(args.depth)
        )
        model = CorrectionResNet(want, args.width, dil, args.padding_mode)
        shape_hat, _ = model(x)
        check(
            x.shape[1] == want and shape_hat.shape[-2:] == x.shape[-2:],
            f"{label}: in_ch == {want} and the model accepts it",
            f"got {x.shape[1]}",
        )

    from cfd_resnet import reconstruct, _rms

    print("\n[4] the dzeta target matches zeta_dp-zeta_sp exactly")
    base.setdefault("target", "dzeta")
    args = SimpleNamespace(**base)
    batch = next(iter(build_loader(pairs, args, shuffle=False)))
    r_sp = batch["r_sp"]
    zs, zd = batch["zeta_sp"], batch["zeta_dp"]
    d = zd - zs
    amps = [
        float(
            torch.log10(
                d[i].pow(2).mean().sqrt() / (r_sp[i].pow(2).mean().sqrt() + 1e-300)
            )
        )
        for i in range(d.shape[0])
    ]
    amp_stats = (
        torch.tensor(
            float(np.mean(amps)), device=torch.device("cpu"), dtype=torch.float64
        ),
        torch.tensor(
            float(np.std(amps) + 1e-8), device=torch.device("cpu"), dtype=torch.float64
        ),
    )

    shape, amp, rms_r_sp = make_target(
        batch, torch.device("cpu"), torch.float64, amp_stats, use_dzeta=True
    )
    d_target = reconstruct(shape, amp, rms_r_sp, amp_stats, shrink=1.0)
    check(
        d_target.shape == d.shape,
        "Computed target matches shape with exact difference",
        f"got {d_target.shape} expected {d.shape}",
    )
    check(
        torch.allclose(d, d_target, rtol=1e-12, atol=0.0),
        "Model target is equal to actual dzeta",
    )
    check(
        torch.equal(rms_r_sp, _rms(batch["r_sp"])),
        "amplitude denominator is rms(r_sp), not rms(psi_sp)",
    )

    # TODO: Add the gamma = 0 check
    # TODO: Check the failure injections

    shutil.rmtree(dir, ignore_errors=True)
    shutil.rmtree(os.path.join(HERE, "_rsp_out"), ignore_errors=True)
    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED:")
        for f in failures:
            print(f"  -{f}")
        return 1
    print("all checks passed")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
