#!/usr/bin/env python
"""Decompose a trained checkpoint's improvement ratio into shape error vs amplitude error.

The per-epoch log tells you *that* the correction is not helping. It does not tell you
which of the two heads to fix, and guessing from the `dAmp` column is not reliable --
on job 14518655 the column pattern suggested the amplitude head was the bottleneck and
the measurement below showed the opposite.

For every sample it recomputes the improvement ratio three ways:

    actual        predicted shape, predicted amplitude   -- what the log reports
    true amp      predicted shape, TRUE amplitude        -- what the shape head is worth
    true shape    TRUE shape,      predicted amplitude   -- what the amplitude head costs

The marginal value of fixing each head is (actual - the corresponding oracle). Fix the
one with the larger gap.

Why both oracles are needed: with shape error eps and amplitude factor f,

    improvement ~= sqrt((f - 1)^2 + f^2 * eps^2)

so the amplitude factor MULTIPLIES the shape error and the two compound. Neither
oracle alone predicts the combined score, and neither alone establishes a ranking.

Run on the training split as well (`--split both`) to separate "the model cannot fit
this grid" from "the model cannot generalise to held-out Re at this grid" -- the two
call for completely different fixes.

Usage:
    python analyse_checkpoint.py runs/<jobid>/best.pt
    python analyse_checkpoint.py logs/best.pt --split both

    # zero-shot on a sweep the model never trained on -- no retraining, no GPU slot
    python analyse_checkpoint.py runs/<jobid>/best.pt --test-dataset dataset_geomfar

    # and the field-level view OF THAT SWEEP. --plot draws one sample; with a test
    # sweep loaded it is drawn from the test sweep by default, because that is the
    # thing you asked to look at. --plot-split val|train|test overrides.
    python analyse_checkpoint.py runs/<jobid>/best.pt --test-dataset dataset_geomfar \
        --plot transfer.png --grid 256
"""

from __future__ import annotations

import argparse
import json
import os
from types import SimpleNamespace

import numpy as np
import torch

import config


def relnorm(pred, true):
    """Per-sample ||pred - true|| / ||true||, as a list."""
    n = pred.shape[0]
    num = torch.linalg.vector_norm((pred - true).reshape(n, -1), dim=1)
    den = torch.linalg.vector_norm(true.reshape(n, -1), dim=1) + 1e-300
    return (num / den).tolist()


@torch.no_grad()
def correction_variants(model, batch, device, dtype, args, rp_stats, amp_mean, amp_std):
    """The three reconstructions, as float64 [N, 1, H, W] fields.

    The single source of truth for the decomposition: `analyse()` reduces these to norms
    for the table, and `--plot` draws them. Two implementations would eventually disagree,
    and a figure that contradicts the metric it is meant to explain is worse than none.

    `actual` goes through cfd_resnet.reconstruct() rather than being rebuilt here, for
    the same reason -- it is the code path training and evaluation actually take.
    The decomposition is --target "c" only.
    """
    from cfd_resnet import _rms, make_input, reconstruct

    amp_stats = (amp_mean, amp_std)
    x = make_input(batch, device, dtype, args, rp_stats)
    sp = batch["psi_sp"].to(device=device)
    res_true = batch["residual"].to(device=device)
    shape_p, amp_p = model(x)

    rms_sp, rms_res = _rms(sp), _rms(res_true)
    shape_hat = shape_p.double()
    shape_hat = shape_hat / (_rms(shape_hat) + 1e-300)  # the head gives a direction
    shape_true = res_true / (rms_res + 1e-300)

    amp_pred_log = (amp_p.double() * amp_std + amp_mean).view(-1, 1, 1, 1)
    amp_true_log = torch.log10(rms_res / rms_sp)

    return {
        "sp": sp,
        "res_true": res_true,
        "actual": reconstruct(shape_p, amp_p, rms_sp, amp_stats),
        "true amp": rms_res * shape_hat,
        "true shape": rms_sp * torch.pow(10.0, amp_pred_log) * shape_true,
        "dAmp": (amp_pred_log - amp_true_log).flatten(),
    }


@torch.no_grad()
def physics_agreement(model, pairs, device, dtype, args, rp_stats, amp_mean, amp_std):
    """Does the corrected field solve the PDE better than the SP field did?

    Every other number in this project measures distance to psi_dp. This one asks a
    different question: the solver's fixed point is `lap(psi) = zet`, so

        r_sp   = lap(psi_sp)          - zet_sp
        r_corr = lap(psi_sp + c_hat)  - zet_sp

    and `‖r_corr‖ / ‖r_sp‖` says whether the correction moved the field toward
    satisfying its own equation or away from it. Nothing has ever checked this, and it
    is not implied by a low L2 error: the model minimises MSE against a globally
    correlated target, while `lap` is HIGH-pass, so grid-scale error in c_hat is
    amplified rather than averaged away. `diagnostics/r_sp_content.py` measured exactly
    that asymmetry -- lag-1 autocorrelation -0.96 for r_sp against +0.9995 for c.

    THE FLOOR IS NOT ZERO, AND READING IT AS ZERO WOULD MANUFACTURE A FAILURE. From the
    identity this project already relies on,

        lap(c) = (zet_dp - zet_sp) - r_sp

    a PERFECT psi-correction leaves `r_corr = zet_dp - zet_sp`, because the model
    corrects psi and not zet. So the achievable target is `‖dzet‖ / ‖r_sp‖`, reported
    alongside, and `‖r_dp‖ / ‖r_sp‖` gives the scale on which a genuine DP field sits.

    Per pair rather than per batch, and keyed on the dataset's own pair list, so the
    halo gets the per-pair `scale` and hole geometry that never reach `make_input`.
    """
    from torch.utils.data.dataloader import default_collate

    from create_cfd_dataset import create_dataset, identity
    from data import geometry_from_key, lap5, psi_halo

    def rms(a):
        return float(np.sqrt(np.mean(a * a)))

    # Same construction as plot_sample, for the same reason: want_r_sp/want_zeta/
    # want_geom_plane mirror build_loader's derivation, and getting them wrong builds a
    # batch without a plane the model expects.
    target = getattr(args, "target", "c")
    ds = create_dataset(
        identity,
        dim=None,
        pairs=pairs,
        want_r_sp=getattr(args, "use_r_sp", False) or target == "dzeta",
        want_zeta=target == "dzeta",
        want_geom_plane=getattr(args, "use_geom_plane", False),
    )
    rows = []
    for i, p in enumerate(ds.pairs):
        batch = default_collate([ds[i]])
        c_hat = (
            correction_variants(
                model, batch, device, dtype, args, rp_stats, amp_mean, amp_std
            )["actual"][0, 0]
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        psi_sp, psi_dp, _ = p.load()
        geom = geometry_from_key(p.key)
        # Irrotational runs write no zet file because zet IS identically zero there --
        # the same branch load_r_sp and poisson_check take. Everywhere else a missing
        # dump must raise, not silently become zeros.
        if p.re < 0:
            zet_sp = zet_dp = np.zeros_like(psi_sp)
        else:
            zet_sp, zet_dp = p.load_zet()

        # psi_halo re-imposes the exact Dirichlet ring, so adding c_hat first and
        # halo-ing after is deliberate: the true field satisfies the BC, and c_hat is
        # NOT zero on the boundary (7-9 % of interior magnitude at 64 %^2, per
        # diagnostics/check_cv_boundary.py). The ring is analytic; the interior is the
        # prediction.
        r_sp = lap5(psi_halo(psi_sp, p.scale, geom)) - zet_sp
        r_corr = lap5(psi_halo(psi_sp + c_hat, p.scale, geom)) - zet_sp
        r_dp = lap5(psi_halo(psi_dp, p.scale, geom)) - zet_dp
        dzet = zet_dp - zet_sp
        # The ORACLE correction, c_true = psi_dp - psi_sp, put through the identical
        # pipeline. By lap(c) = dzet - r_sp it must land on the floor, so `oracle`
        # and `floor` agreeing is an end-to-end proof that the halo, the stencil, the
        # sign convention and the floor are all right. If they ever diverge, distrust
        # this whole table before distrusting the model.
        r_true = lap5(psi_halo(psi_dp, p.scale, geom)) - zet_sp

        n_sp = rms(r_sp) + 1e-300
        rows.append(
            dict(
                grid=p.grid_nx,
                re=float(p.re),
                geom=p.key,
                r_sp=rms(r_sp),
                ratio=rms(r_corr) / n_sp,
                floor=rms(dzet) / n_sp,
                oracle=rms(r_true) / n_sp,
                dp=rms(r_dp) / n_sp,
            )
        )
    return rows


def report_physics(rows, name):
    """Per-grid medians, then the verdict against the floor rather than against zero."""
    grids = sorted({r["grid"] for r in rows})
    print()
    print("=" * 78)
    print(f"PHYSICS AGREEMENT -- {name}   (rms of lap(psi) - zet, relative to r_sp)")
    print("=" * 78)
    print(
        f"  {'grid':>6} {'n':>4} {'r_corr/r_sp':>13} {'floor(dzet)':>13} "
        f"{'oracle c':>11} {'r_dp/r_sp':>11}  verdict"
    )
    out = {}
    for g in grids:
        sel = [r for r in rows if r["grid"] == g]
        ratio = float(np.median([r["ratio"] for r in sel]))
        floor = float(np.median([r["floor"] for r in sel]))
        oracle = float(np.median([r["oracle"] for r in sel]))
        dp = float(np.median([r["dp"] for r in sel]))
        if ratio >= 1.0:
            verdict = "WORSE than doing nothing"
        elif ratio <= 1.5 * floor:
            verdict = "at the floor"
        else:
            verdict = "helps, above floor"
        # r_dp in scientific notation: it is the SELF-CHECK on this whole metric -- a
        # genuine DP field must satisfy its own discrete equation to near machine
        # precision (zet_dump_check.py measures 2.1e-06 relative), and a wrong sign
        # convention would put it near 2 rather than near 0. "0.0000" hides which.
        print(
            f"  {g:>6} {len(sel):>4} {ratio:>13.4f} {floor:>13.4f} {oracle:>11.4f} "
            f"{dp:>11.2e}  {verdict}"
        )
        out[str(g)] = dict(ratio=ratio, floor=floor, oracle=oracle, r_dp=dp, n=len(sel))

    overall = float(np.median([r["ratio"] for r in rows]))
    floor_all = float(np.median([r["floor"] for r in rows]))
    print()
    print(
        f"  median over {len(rows)} pair(s): r_corr/r_sp = {overall:.4f}, "
        f"floor = {floor_all:.4f}"
    )
    print(
        f"  worse than the SP field on {sum(r['ratio'] >= 1.0 for r in rows)}"
        f"/{len(rows)} pair(s)"
    )
    print()
    print("  Below 1.0 the correction improves PDE agreement; the floor is what a")
    print("  PERFECT psi-correction would leave, since it does not correct zet.")
    print(
        "  This is a DIFFERENT question from val_improvement and can disagree with it."
    )
    return dict(
        median_ratio=overall,
        median_floor=floor_all,
        n_pairs=len(rows),
        n_worse=sum(r["ratio"] >= 1.0 for r in rows),
        per_grid=out,
    )


def analyse(model, loader, device, dtype, args, rp_stats, amp_mean, amp_std):
    rows = []
    for batch in loader:
        v = correction_variants(
            model, batch, device, dtype, args, rp_stats, amp_mean, amp_std
        )
        res_true = v["res_true"]
        d = v["dAmp"].tolist()
        scores = {
            k: relnorm(v[k], res_true) for k in ("actual", "true amp", "true shape")
        }
        rp = batch["run_params"]
        # Snapshot index per row: with --snapshots train the TRAIN table mixes
        # converged fields with partially converged ones, whose corrections are
        # orders of magnitude larger, and without this column a reader cannot tell
        # which rows are which. Absent for checkpoints predating the flag.
        snap = batch.get("snapshot")
        # Absent only for a batch built by something that predates the key; every
        # dataset built here emits it.
        gkey = batch.get("geom_key")
        for i, g in enumerate(batch["grid_nx"].tolist()):
            rows.append(
                {
                    "grid": int(g),
                    "re": float(rp[i, 0]),
                    "snap": int(snap[i]) if snap is not None else 0,
                    "geom": gkey[i] if gkey is not None else "",
                    "dAmp": d[i],
                    **{k: s[i] for k, s in scores.items()},
                }
            )
    return rows


def report(rows, label):
    keys = ("actual", "true amp", "true shape")
    grids = sorted({r["grid"] for r in rows})

    # The snap column is printed only when there is something in it, so the table
    # is byte-identical to every previous run's for a converged-only analysis.
    show_snap = any(r.get("snap") for r in rows)
    snap_hdr = f" {'snap':>5}" if show_snap else ""
    print(f"\n=== {label} ({len(rows)} samples) ===")
    print(
        f"{'grid':>6} {'re':>6}{snap_hdr} {'dAmp':>7} {'actual':>9} "
        f"{'true amp':>9} {'true shape':>11}"
    )
    for r in sorted(rows, key=lambda q: (q["grid"], q["re"], q.get("snap", 0))):
        snap_col = f" {r.get('snap', 0):>5}" if show_snap else ""
        print(
            f"{r['grid']:>6} {r['re']:>6.2f}{snap_col} {r['dAmp']:>+7.2f} "
            f"{r['actual']:>9.3f} {r['true amp']:>9.3f} {r['true shape']:>11.3f}"
        )

    print(f"\n{'':<13}" + "".join(f"{g:>9}" for g in grids) + f"{'ROBUST':>9}")
    agg = {}
    for k in keys:
        med = [float(np.median([r[k] for r in rows if r["grid"] == g])) for g in grids]
        agg[k] = float(np.mean(med))
        print(f"{k:<13}" + "".join(f"{v:>9.3f}" for v in med) + f"{agg[k]:>9.3f}")

    # Per geometry, but only when there is more than one -- on a single-geometry split
    # this would be the ROBUST line again under a different heading, and the table is
    # byte-identical to every previous run's without it.
    geoms = sorted({r.get("geom", "") for r in rows} - {""})
    if len(geoms) > 1:
        print(
            f"\n{'geometry':<26}{'n':>4}{'actual':>9}{'true amp':>10}{'true shape':>12}"
        )
        for gk in geoms:
            sub = [r for r in rows if r.get("geom") == gk]
            gg = sorted({r["grid"] for r in sub})
            line = f"{gk:<26}{len(sub):>4}"
            for k in keys:
                med = [
                    float(np.median([r[k] for r in sub if r["grid"] == g])) for g in gg
                ]
                line += (
                    f"{float(np.mean(med)):>9.3f}"
                    if k == "actual"
                    else f"{float(np.mean(med)):>10.3f}"
                    if k == "true amp"
                    else f"{float(np.mean(med)):>12.3f}"
                )
            print(line)
        print(
            "  (same robust aggregate, computed within each geometry. On a model "
            "trained\n   on several, this is where a held-out geometry shows itself.)"
        )

    print(
        f"\nmarginal value of fixing the AMPLITUDE head: "
        f"{agg['actual'] - agg['true amp']:+.3f}"
    )
    print(
        f"marginal value of fixing the SHAPE     head: "
        f"{agg['actual'] - agg['true shape']:+.3f}"
    )
    print(
        "(medians per grid; ROBUST = mean of those, the metric best.pt is selected on)"
    )
    return agg


def pick_pair(splits, cli):
    """Choose the single pair to draw, and say which one it was.

    A random sample you cannot identify afterwards is not a diagnostic, so the choice is
    always printed and --sample-seed makes it reproducible.
    """
    candidates = [(name, p) for name, ps in splits.items() for p in ps]
    if cli.grid is not None:
        candidates = [(n, p) for n, p in candidates if p.grid_nx == cli.grid]
    if cli.re is not None:
        candidates = [(n, p) for n, p in candidates if abs(p.re - cli.re) < 1e-9]
    if not candidates:
        raise SystemExit(
            f"[plot] no sample matches grid={cli.grid} re={cli.re} in split(s) "
            f"{list(splits)}"
        )
    rng = np.random.RandomState(cli.sample_seed)
    return candidates[int(rng.randint(len(candidates)))]


def resolve_plot_split(todo, cli):
    """Narrow `todo` to the split --plot-split names, resolving the `test` alias.

    Default is `auto`, which means the TEST sweep when there is one. Drawing at random
    across train+val+test would give a test sample only about a third of the time, and
    a transfer figure you have to re-roll for is not a diagnostic -- the point of
    passing --test-dataset alongside --plot is to look at the sweep the model never
    trained on. `pick_pair` prints the split it drew from either way.
    """
    test_key = next((k for k in todo if k.startswith("test:")), None)
    want = cli.plot_split
    if want == "auto":
        return {test_key: todo[test_key]} if test_key else todo
    if want == "test":
        if test_key is None:
            raise SystemExit(
                "[plot] --plot-split test needs --test-dataset <sweep>; "
                f"only {sorted(todo)} are loaded"
            )
        return {test_key: todo[test_key]}
    if want not in todo:
        raise SystemExit(
            f"[plot] --plot-split {want} but that split is not loaded "
            f"(have {sorted(todo)}). --split controls which of train/val is built."
        )
    return {want: todo[want]}


def plot_sample(model, splits, cli, device, dtype, args, rp_stats, amp_mean, amp_std):
    """Draw the shape/amplitude/combined breakdown for ONE pair drawn from `splits`.

    `splits` has already been narrowed by `resolve_plot_split`, so which split this
    draws from is decided there; `pick_pair` then chooses within it and prints what it
    picked, because a random sample you cannot identify afterwards is not a diagnostic.

    Builds a one-pair dataset directly rather than scanning the full loader for a
    match, which means it must mirror `build_loader`'s want_r_sp/want_zeta derivation
    by hand -- see the comment at that call. The two must move together: they did not
    until 2026-08-06, and plotting an --r-sp or --target dzeta checkpoint died on a
    missing batch key.

    Returns nothing; the figure goes to `cli.plot` (a path) or to the screen, and the
    per-variant improvement ratios are printed. This is the field-level companion to
    the aggregate table `report()` prints -- one sample, so read it for structure
    rather than for a number.
    """
    from torch.utils.data import default_collate

    from create_cfd_dataset import create_dataset, identity
    from ml_plotter import plot_correction_breakdown

    split_name, pair = pick_pair(splits, cli)
    print(
        f"\n[plot] {split_name} sample: grid={pair.grid_nx} re={pair.re} "
        f"scale={pair.scale} key={pair.key}"
    )

    # One-pair dataset rather than scanning the full loader for a match (smoke_test.py
    # builds its single real batch the same way).
    #
    # want_r_sp/want_zeta mirror build_loader's derivation. They were left at their
    # defaults here, so plotting a checkpoint trained with --r-sp or --target dzeta
    # built a batch without the plane the model expects and died in correction_variants
    # on a missing key -- a crash rather than a wrong figure, but only because the key
    # is absent rather than zero.
    target = getattr(args, "target", "c")
    dataset = create_dataset(
        identity,
        dim=None,
        pairs=[pair],
        want_r_sp=getattr(args, "use_r_sp", False) or target == "dzeta",
        want_zeta=target == "dzeta",
        want_geom_plane=getattr(args, "use_geom_plane", False),
    )
    batch = default_collate([dataset[0]])
    v = correction_variants(
        model, batch, device, dtype, args, rp_stats, amp_mean, amp_std
    )

    def f(t):
        return t[0, 0].detach().cpu().numpy()

    dp = f(v["sp"]) + f(v["res_true"])
    d_amp = float(v["dAmp"][0])
    ratios = plot_correction_breakdown(
        dp,
        f(v["res_true"]),
        f(v["actual"]),
        f(v["true amp"]),
        f(v["true shape"]),
        info=(
            f"{split_name}  grid={pair.grid_nx}  Re={pair.re}  "
            f"dAmp={d_amp:+.2f} (x{10**d_amp:.2f})"
        ),
        save_path=cli.plot or None,
    )
    for k, r in ratios.items():
        # Panel labels carry newlines for the figure; flatten them for the console.
        print(f"[plot]   {' '.join(k.split()):<44} imp={r:.3f}")
    if cli.plot:
        print(f"[plot] wrote {cli.plot}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("checkpoint", help="Path to best.pt")
    p.add_argument(
        "--split",
        choices=["val", "train", "both", "none"],
        default="val",
        help="'both' separates a fitting failure from a generalisation failure. "
        "'none' scores only --test-dataset, which is what transfer_chunked.py wants: "
        "re-scoring val in every chunk costs a full pass for a number that does not "
        "change between them.",
    )
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Where to run the forward passes. CPU is fine to 1024^2; "
        "2048^2 needs cuda -- a dilated convolution over 4.19 M pixels "
        "is what made a 12 h CPU job finish nothing.",
    )
    p.add_argument(
        "--plot",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help="Draw the shape/amplitude/combined breakdown for ONE sample. Give a path "
        "to save a PNG, or pass --plot with no path to show it interactively.",
    )
    p.add_argument(
        "--plot-split",
        choices=["auto", "val", "train", "test"],
        default="auto",
        help="Which split the plotted sample is drawn from. 'test' means the "
        "--test-dataset sweep. Default 'auto' = the test sweep when one is given, "
        "otherwise whatever --split loaded.",
    )
    p.add_argument(
        "--grid", type=int, default=None, help="Pin the plotted sample's grid."
    )
    p.add_argument(
        "--re", type=float, default=None, help="Pin the plotted sample's Re."
    )
    p.add_argument(
        "--sample-seed",
        type=int,
        default=None,
        help="Seed for the random pick, so a figure can be regenerated. Default: "
        "genuinely random (the chosen pair is always printed either way).",
    )
    p.add_argument(
        "--test-dataset",
        default=None,
        help="Score the checkpoint on a sweep it never trained on -- the zero-shot "
        "transfer test. No retraining, so it needs no GPU. Training statistics are "
        "kept, which is the point: the model must cope with the new distribution "
        "rather than be re-standardised into it.",
    )
    p.add_argument(
        "--test-re-values",
        type=float,
        nargs="+",
        default=None,
        help="Restrict the test sweep to these Re.",
    )
    p.add_argument(
        "--test-scales",
        type=int,
        nargs="+",
        default=None,
        help="Restrict the test sweep to these scale values.",
    )
    p.add_argument(
        "--test-grids",
        type=int,
        nargs="+",
        default=None,
        help="Restrict the test sweep to these grid sizes.",
    )
    p.add_argument(
        "--out-tag",
        default="",
        help="Suffix for the transfer json, so a chunked run does not "
        "overwrite itself: transfer_<sweep><tag>.json. Set by "
        "transfer_chunked.py; not normally passed by hand.",
    )
    p.add_argument(
        "--physics",
        action="store_true",
        help="Score PDE agreement instead of the L2 tables: rms(lap(psi_sp+c) - zet_sp) "
        "against rms(lap(psi_sp) - zet_sp), with the dzet floor a perfect "
        "psi-correction would still leave. A DIFFERENT question from "
        "val_improvement, and it can disagree with it. Needs a sweep with a "
        "vorticity dump (snap3/snap8 have one; spdpconv does not). Writes "
        "physics_<split>.json beside the checkpoint. One forward pass per pair, so "
        "restrict with --test-grids on CPU.",
    )
    cli = p.parse_args(argv)

    ck = torch.load(cli.checkpoint, map_location="cpu", weights_only=False)
    a = dict(ck["args"])
    print(f"checkpoint: {cli.checkpoint}  (epoch {ck['epoch']})")
    print(
        f"  dataset={a['dataset']} min_side={a['min_side']} "
        f"held_out_re={a.get('held_out_re')} cv_folds={a.get('cv_folds', 0)} "
        f"fold={a.get('fold', 0)} seed={a['seed']}"
    )
    print(
        f"  width={a['width']} depth={a['depth']} amp_weight={a['amp_weight']} "
        f"loss={a['loss']}"
    )
    # `val` is None -- not missing -- on a --no-val deployment checkpoint. Distinguish
    # the two: a missing key is an old checkpoint, a null one is a run that trained on
    # everything and therefore has no held-out number by construction.
    v = ck.get("val") or {}
    if a.get("no_val"):
        print(
            "  recorded val: NONE -- trained with --no-val on every pair. There is no "
            "held-out score for this checkpoint; quote the cross-validation plateau."
        )
    else:
        print(
            f"  recorded val: improvement={v.get('improvement', float('nan')):.4f} "
            f"robust={v.get('improvement_robust', float('nan')):.4f} "
            f"relL2={v.get('relL2', float('nan')):.4f}"
        )

    if a.get("dataset"):
        config.set_dataset(a["dataset"])

    # Imported after set_dataset so the index path resolves from the final config.
    from cfd_resnet import (
        dilations_for,
        N_PARAMS_BASE,
        N_PARAMS_CONVERGENCE,
        N_PARAMS_GEOM,
        CorrectionResNet,
        build_loader,
        derive_params,
    )
    from create_cfd_dataset import (
        apply_snapshot_policy,
        cv_folds_re,
        pick_held_out_re,
        split_pairs,
    )
    from data import (
        geometry_features,
        load_test_pairs,
        pairs_from_datasets,
        pairs_from_index,
        select_pairs,
    )

    args = SimpleNamespace(**a)
    args.num_workers = cli.num_workers
    # CPU was hardcoded here until 2026-08-11, on the reasoning that scoring is one
    # forward pass per pair and needs no GPU slot. That holds to 1024^2 and breaks at
    # 2048^2: the trunk's dilations reach 32, and a dilated convolution over 4.19 M
    # pixels falls off the CPU's fast path badly enough that a 12 h serial job scored
    # the validation split and none of the nine test pairs. Same weights, same result
    # -- the only difference is where the convolutions run.
    if cli.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "[device] --device cuda but torch.cuda.is_available() is False. On ARCHER2 "
            "this needs a GPU allocation and the pytorch GPU module; on a login node it "
            "will never be true."
        )
    device = torch.device(cli.device)
    dtype = torch.float64 if args.precision == "f64" else torch.float32

    # Snapshot policy has to be reproduced too, or the conditioning statistics are
    # rebuilt from the wrong training set. 'none' for anything predating the flag.
    args.snapshots = a.get("snapshots", "none")
    args.use_convergence = a.get("use_convergence", False)
    # Defaulted HERE, not down at the in_channels block: rp_train below reads
    # use_geom_params, and `args` is a SimpleNamespace rebuilt from the checkpoint, so
    # a flag absent from an older run raises AttributeError rather than being False.
    # Setting them late meant every pre-2026-08-11 checkpoint crashed on this path.
    args.use_geom_plane = a.get("use_geom_plane", False)
    args.use_geom_params = a.get("use_geom_params", False)
    # A checkpoint trained on POOLED sweeps has to be rebuilt from the same pool, or
    # rp_stats is fitted on a fraction of the training set and the split is a
    # different one. `datasets` is absent on every single-sweep checkpoint.
    trained_on = a.get("datasets")
    if trained_on:
        names = [n.strip() for n in str(trained_on).split(",") if n.strip()]
        print(f"  trained on {len(names)} pooled sweep(s): {', '.join(names)}")
        pairs = [
            q
            for q in pairs_from_datasets(
                names, include_snapshots=args.snapshots != "none"
            )
            if q.both_converged
        ]
    else:
        pairs = [
            q
            for q in pairs_from_index(include_snapshots=args.snapshots != "none")
            if q.both_converged
        ]
    if args.min_side is not None:
        pairs = [q for q in pairs if q.grid_nx >= args.min_side]
    if args.max_side is not None:
        pairs = [q for q in pairs if q.grid_nx <= args.max_side]

    if getattr(args, "no_val", False):
        # A --no-val checkpoint saw every pair. Reconstructing a split here would be
        # actively misleading: pick_held_out_re would invent a "validation" set out of
        # data this model trained on, and the table would print a TRAINING number under
        # the heading `val`. So there is no val split, and `train` is labelled as what
        # it is.
        held, train_pairs, val_pairs = [], list(pairs), []
        train_pairs, _ = apply_snapshot_policy(train_pairs, [], args.snapshots)
        print(
            f"  --no-val checkpoint: {len(train_pairs)} pair(s), ALL of them trained "
            f"on (snapshots={args.snapshots})"
        )
        if cli.split in ("val", "both"):
            raise SystemExit(
                "[split] this checkpoint trained on everything, so there is no "
                "validation set to score. Use --split train to see its fit on the data "
                "it saw, or --test-dataset <sweep> for the only honest number "
                "available -- a sweep it never trained on."
            )
    else:
        if getattr(args, "cv_folds", 0) > 1:
            held = cv_folds_re(pairs, args.cv_folds, seed=args.seed)[
                args.fold % args.cv_folds
            ]
        else:
            held = pick_held_out_re(pairs, args.held_out_re, seed=args.seed)
        train_pairs, val_pairs = split_pairs(pairs, held_out_re=held)
        train_pairs, val_pairs = apply_snapshot_policy(
            train_pairs, val_pairs, args.snapshots
        )
        print(
            f"  held-out Re={held} -> {len(train_pairs)} train / {len(val_pairs)} val"
            f"  (snapshots={args.snapshots})"
        )

    # Conditioning stats must be rebuilt from TRAIN pairs exactly as main() did.
    snap_args = ()
    if args.use_convergence:
        snap_args = (
            np.array([q.snap_error for q in train_pairs], dtype=np.float64),
            np.array([q.snapshot for q in train_pairs], dtype=np.float64),
        )
    # grid_nx last, and passed by keyword so it lands correctly whether or not
    # snap_args supplied the two convergence columns. It must be here: these stats
    # standardise what batch_params builds, and batch_params conditions on the grid.
    rp_train = derive_params(
        np.array([q.re for q in train_pairs], dtype=np.float64),
        np.array([q.scale for q in train_pairs], dtype=np.float64),
        *snap_args,
        grid_nx=np.array([q.grid_nx for q in train_pairs], dtype=np.float64),
        # Must match what main() standardised against, or every conditioning plane is
        # offset and the checkpoint is scored under a distribution it never saw.
        geom=(
            np.stack(
                [geometry_features(q.key, q.grid_nx, q.scale) for q in train_pairs]
            )
            if args.use_geom_params
            else None
        ),
    )
    rp_stats = (
        torch.tensor(rp_train.mean(0), device=device, dtype=dtype),
        torch.tensor(rp_train.std(0) + 1e-8, device=device, dtype=dtype),
    )
    # On `device`, not implicitly on CPU: correction_variants multiplies them into
    # fields that now live wherever --device says, and a CPU scalar there is a silent
    # per-sample transfer at best and a device mismatch at worst.
    amp_mean, amp_std = (
        torch.tensor(x, dtype=torch.float64, device=device) for x in ck["amp_stats"]
    )
    print(f"  amp_stats: mean={amp_mean.item():.4f} std={amp_std.item():.4f}")

    # Every flag that changes the input stack or the architecture needs a default here,
    # or an older checkpoint gets silently re-analysed under the wrong model. `args` comes
    # from SimpleNamespace(**a), so a flag absent from an old run is not merely False --
    # attribute access raises. Set it back onto `args` too, since make_input() reads it
    # from there.
    args.use_laplacian = a.get("use_laplacian", False)
    args.use_r_sp = a.get("use_r_sp", False)
    # "c" is the pre-2b behaviour, so every checkpoint written before --target existed
    # is correctly rebuilt as a c-target run. make_input and build_loader both read
    # this off `args`.
    args.target = a.get("target", "c")

    # (use_geom_plane / use_geom_params are defaulted much earlier -- rp_train needs
    # them before this point.)
    in_ch = 1 + (2 if args.use_velocity else 0) + (2 if args.use_coords else 0)
    if args.use_params:
        in_ch += N_PARAMS_BASE
        in_ch += N_PARAMS_CONVERGENCE if args.use_convergence else 0
        in_ch += N_PARAMS_GEOM if args.use_geom_params else 0
    in_ch += 1 if args.use_laplacian else 0
    in_ch += 1 if args.use_r_sp else 0
    in_ch += 1 if args.target == "dzeta" else 0  # zeta_sp; mirrors cfd_resnet.main()
    in_ch += 1 if args.use_geom_plane else 0
    # From the checkpoint when it records them, else the legacy wrap. This one cannot
    # be caught by load_state_dict: dilation changes no parameter shape, so rebuilding
    # a 1:2:4:8:16:32:64:128 model as the wrapped 1,2,4,8,16,32,1,2 loads cleanly and
    # scores a different receptive field with nothing in the log looking wrong.
    dil = dilations_for(args.depth, a.get("dilations"))
    # Checkpoints written before --padding-mode existed were all trained with zero
    # padding, which is no longer the default. Without this fallback every run up to
    # 14519841 would be silently re-analysed under the wrong architecture.
    pad = a.get("padding_mode", "zeros")
    model = CorrectionResNet(in_ch, args.width, dil, pad).to(dtype).to(device)
    print(
        f"  rebuilt: in_ch={in_ch} width={args.width} depth={args.depth} "
        f"padding={pad} laplacian={args.use_laplacian} r_sp={args.use_r_sp} "
        f"target={args.target} convergence={args.use_convergence} "
        f"geom_plane={args.use_geom_plane} geom_params={args.use_geom_params} "
        f"dilations={','.join(str(d) for d in dil)} rf={model.receptive_field}"
    )
    model.load_state_dict(ck["model"])
    model.eval()

    todo = {"val": val_pairs, "train": train_pairs}
    if cli.split == "none":
        todo = {}
    elif cli.split != "both":
        todo = {cli.split: todo[cli.split]}

    # A sweep the checkpoint never trained on. This is the ZERO-SHOT transfer path:
    # no retraining, so it costs one forward pass per pair and needs no GPU slot.
    #
    # rp_stats and amp_mean/amp_std above are the TRAINING statistics and stay that
    # way -- they are what the weights were fitted against. Recomputing them on the
    # test sweep would hand the model differently-scaled inputs than it ever saw and
    # turn a distribution shift into something that looks like generalisation.
    if cli.test_dataset:
        test_pairs = select_pairs(
            [p for p in load_test_pairs(cli.test_dataset) if p.both_converged],
            min_side=args.min_side,
            max_side=args.max_side,
            re_values=cli.test_re_values,
            scales=cli.test_scales,
            grids=cli.test_grids,
        )
        if not test_pairs:
            raise SystemExit(
                f"[test] no pairs left in {cli.test_dataset} after filtering"
            )
        print(
            f"\n  test sweep {cli.test_dataset}: {len(test_pairs)} pair(s)  "
            f"Re={sorted({float(p.re) for p in test_pairs})}  "
            f"grids={sorted({p.grid_nx for p in test_pairs})}"
        )
        todo[f"test:{cli.test_dataset}"] = test_pairs

    if not todo:
        raise SystemExit("--split none scores nothing without --test-dataset <sweep>")

    if cli.plot is not None:
        chosen = resolve_plot_split(todo, cli)
        plot_sample(
            model, chosen, cli, device, dtype, args, rp_stats, amp_mean, amp_std
        )
        # Plotting is one forward pass on one pair; the tables and transfer_<sweep>.json
        # are a full pass over every split. Say so rather than leaving someone to wonder
        # why --test-dataset --plot wrote a figure and no json.
        if cli.test_dataset:
            print(
                f"\n[plot] figure only. For the numbers and "
                f"transfer_{cli.test_dataset}.json, re-run without --plot."
            )
        return 0

    if cli.physics:
        # Its own mode rather than an extra column on the tables: it is one forward pass
        # per pair either way, and doubling that to print both is a real cost at 1024^2.
        payload = {
            "checkpoint": os.path.abspath(cli.checkpoint),
            "trained_on": a.get("dataset"),
            "splits": {},
        }
        for name, ps in todo.items():
            rows = physics_agreement(
                model, ps, device, dtype, args, rp_stats, amp_mean, amp_std
            )
            payload["splits"][name] = report_physics(rows, name)
            payload["splits"][name]["per_pair"] = rows
        dest = os.path.join(
            os.path.dirname(os.path.abspath(cli.checkpoint)),
            f"physics{cli.out_tag}.json",
        )
        with open(dest, "w") as fh:
            json.dump(payload, fh, indent=2)
        print(f"\n[out] {dest}")
        return 0

    out, rows_by_split = {}, {}
    for name, ps in todo.items():
        # batch_floor=1: nothing here takes a gradient, and at 2048^2 the sampler's
        # training floor of 2 doubles peak activation memory for no benefit -- enough
        # to OOM a workstation part way through the grid. Results are unchanged: the
        # network has no normalisation layers, so every per-sample row is independent
        # of what it was batched with.
        loader = build_loader(ps, args, shuffle=False, batch_floor=1)
        rows_by_split[name] = analyse(
            model, loader, device, dtype, args, rp_stats, amp_mean, amp_std
        )
        out[name] = report(rows_by_split[name], name)

    # Persist the transfer result next to the checkpoint it came from. stdout is fine
    # for reading once; a write-up needs the numbers on disk, and beside best.pt is
    # where every other artefact for that run already lives (best.json, shrink.json).
    if cli.test_dataset:
        key = f"test:{cli.test_dataset}"
        dest = os.path.join(
            os.path.dirname(os.path.abspath(cli.checkpoint)),
            f"transfer_{cli.test_dataset}{cli.out_tag}.json",
        )
        payload = {
            "checkpoint": os.path.abspath(cli.checkpoint),
            "trained_on": a.get("dataset"),
            "test_dataset": cli.test_dataset,
            "n_pairs": len(todo[key]),
            "re_values": sorted({float(p.re) for p in todo[key]}),
            "grids": sorted({int(p.grid_nx) for p in todo[key]}),
            "filters": {
                "re_values": cli.test_re_values,
                "scales": cli.test_scales,
                "grids": cli.test_grids,
                "min_side": args.min_side,
                "max_side": args.max_side,
            },
            # The oracle decomposition per split, so the transfer number can be read
            # against the val number it should be compared with.
            "aggregate": out,
            "per_pair": rows_by_split[key],
        }
        with open(dest, "w") as fh:
            json.dump(payload, fh, indent=2)
        print(f"\n[test] wrote {dest}")

    if len(out) >= 2 and "train" in out and "val" in out:
        print("\n=== train vs val, 'true amp' (i.e. the shape head alone) ===")
        print(
            f"  train {out['train']['true amp']:.3f}   val {out['val']['true amp']:.3f}"
        )
        print(
            "  A grid that is bad on BOTH is a fitting failure -- more capacity, longer\n"
            "  schedule. A grid that is good on train and bad on val is a generalisation\n"
            "  failure -- more data or a different split, and capacity will make it worse."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
