from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING

import numpy as np
import matplotlib.pyplot as plt

# NOTE: seaborn is imported lazily inside the functions that use it (the SVC /
# phase-plot helpers) so that importing this module for plot_loss_curves alone
# -- e.g. from cfd_resnet.py on ARCHER2 -- does not require seaborn to be present.
#
# pandas gets the same treatment, for a harder reason: on ARCHER2 the pandas wheel and
# the pytorch module's numpy disagree on the compiled numpy ABI, so a module-level
# import aborts the training job before it starts. Only visualise_score_distribution
# constructs a DataFrame; the phase-plot helpers just call methods on one they were
# handed, and plot_loss_curves / plot_correction_breakdown never touch pandas at all.
if TYPE_CHECKING:  # annotations only; `from __future__ import annotations` defers them
    import pandas as pd

# scripts/ already owns the field-drawing conventions for this project (imshow with
# origin="lower", aspect="equal", the [y, x] indexing, colourbar placement). Same
# sys.path insert as data.py:15. The helpers below are underscore-private -- reaching
# into another module's internals -- but a second copy of those conventions would drift
# from the solver-side plots, which is worse.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from plotter import _show_field  # noqa: E402

root_blue = "#0066cc"
signal_red = "#e00000"


def visualise_phaseA_data(data: pd.DataFrame):
    import seaborn as sns

    palette = sns.color_palette("Set1", n_colors=2)
    label_names = {1: "double", 0: "single"}
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    for lbl, colour in zip([0, 1], palette):
        sub = data[data["label"] == lbl]
        ax.scatter(
            sub["sig_fig_res"],
            sub["re"],
            sub["log2_scale"],
            color=colour,
            label=label_names[lbl],
            depthshade=True,
        )
    ax.set_xlim(0, 1e-7)
    ax.set_xlabel("sig_fig_res")
    ax.set_ylabel("re")
    ax.set_zlabel("log2_scale")
    ax.legend(title="precision")
    plt.show()


def visualise_phaseB_data(data: pd.DataFrame):
    import seaborn as sns

    data = data[["re", "mean_ke", "hf_frac", "skew", "label"]].copy()
    data["label"] = data["label"].map({0: "single", 1: "double"})
    data["mean_ke"] = np.log10(data["mean_ke"])
    palette = {"single": signal_red, "double": root_blue}
    g = sns.pairplot(data, hue="label", palette=palette)
    g.figure.tight_layout()
    plt.show()


def visualise_score_distribution(scores, labels):
    import seaborn as sns
    import pandas as pd  # lazy: see the note at the top of this module

    df = pd.DataFrame(
        {
            "score": scores,
            "label": pd.Series(labels).map({0: "single", 1: "double"}).to_numpy(),
        }
    )
    palette = {"single": signal_red, "double": root_blue}
    sns.kdeplot(
        data=df, x="score", hue="label", fill=True, common_norm=False, palette=palette
    )
    plt.axvline(0, ls="--", c="k", lw=1)  # SVC decision boundary
    plt.xlabel("SVC decision score (out-of-fold)")
    plt.tight_layout()
    plt.show()


def plot_permutation_test(score, perm_scores, pvalue):
    import seaborn as sns

    sns.histplot(perm_scores, stat="density")
    plt.axvline(score, color=signal_red, label=f"real = {score:.3f}\np = {pvalue:.3f}")
    plt.axvline(0.5, ls="--", color="k")
    plt.xlabel("CV accuracy under shuffled labels")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_roc(fpr, tpr, auc):
    plt.plot(fpr, tpr, color=root_blue, label=f"AUC = {auc:.2f}")
    plt.plot([0, 1], [0, 1], ls="--", color="k")
    plt.xlabel("false positive rate")
    plt.ylabel("true positive rate")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_loss_curves(train_losses, val_losses=None, save_path=None, title=None):
    """Train (and optional val) loss vs epoch.

    Losses span several orders of magnitude over training, so the y-axis is log
    -- a linear axis would flatten everything after the first epoch into a line
    on the floor. Pass ``save_path`` to write a PNG (headless-safe); omit it to
    ``plt.show()`` interactively. Safe to call every epoch with the growing
    history lists to get a figure that updates "live" on disk.
    """
    epochs = range(1, len(train_losses) + 1)
    fig, ax = plt.subplots()
    ax.plot(epochs, train_losses, "o-", color=root_blue, label="train")
    if val_losses is not None:
        ax.plot(epochs, val_losses, "o-", color=signal_red, label="val")
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    if title:
        ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)  # free the figure so calling this each epoch doesn't leak
    else:
        plt.show()


def _rel(a, b):
    """||a - b|| / ||b||, the improvement ratio's definition on a single field."""
    den = float(np.sqrt((b**2).sum()))
    return float(np.sqrt(((a - b) ** 2).sum()) / den) if den else float("nan")


def plot_correction_breakdown(
    psi_dp,
    res_true,
    res_actual,
    res_shape_only,
    res_amp_only,
    *,
    info: str | None = None,
    save_path: str | None = None,
):
    """Show what the two heads each contribute, on one sample.

    The improvement ratio says a correction helped or hurt but not *how* it failed --
    right shape at the wrong magnitude looks the same as a structurally wrong field.
    These are the same three reconstructions ``analyse_checkpoint.py`` scores:

        res_actual      predicted shape, predicted amplitude
        res_shape_only  predicted shape, TRUE amplitude       -> isolates the shape head
        res_amp_only    TRUE shape,      predicted amplitude  -> isolates the amp head

    All arrays are [y, x] float64 corrections in psi units (NOT normalised), and
    ``res_true = psi_dp - psi_sp`` is the target.

    Two panel groups, each on ITS OWN SHARED colour scale. That is the whole point: with
    per-panel autoscaling every panel renders identically and the figure conveys nothing.

      row 1  is the predicted correction right?   psi_dp, res_true, res_actual, and the
             prediction error res_actual - res_true. Panels 2-4 share a scale, so a
             correction that is the right shape at the wrong size is immediately visible
             as a faint or saturated panel rather than a differently-shaped one.
      row 2  does applying it help?  the field error remaining after each variant. All
             four share a scale, and the leftmost (uncorrected) is the reference every
             other panel is judged against -- it scores exactly 1.000 by definition.

    The corrected FIELDS are deliberately not drawn. The correction is ~1e-5 of psi, so
    psi_sp + correction and psi_dp are visually identical; only the errors carry signal.
    """
    fields = {
        "res_true": np.asarray(res_true, dtype=np.float64),
        "actual": np.asarray(res_actual, dtype=np.float64),
        "shape_only": np.asarray(res_shape_only, dtype=np.float64),
        "amp_only": np.asarray(res_amp_only, dtype=np.float64),
    }
    psi_dp = np.asarray(psi_dp, dtype=np.float64)
    rt = fields["res_true"]

    # Applying correction c leaves the field error (c - res_true); the improvement ratio
    # is its norm relative to ||res_true||. c = 0 is "predict nothing" and scores exactly
    # 1.000, which is what makes it the reference panel.
    applied = {
        "uncorrected\n(predict nothing)": np.zeros_like(rt),
        "shape only\n(predicted shape, true amp)": fields["shape_only"],
        "amplitude only\n(true shape, predicted amp)": fields["amp_only"],
        "combined\n(both predicted)": fields["actual"],
    }
    errs = {k: c - rt for k, c in applied.items()}
    ratios = {k: _rel(c, rt) for k, c in applied.items()}

    # One symmetric scale per group. A single colourbar per group rather than one per
    # panel: the whole design is that these are directly comparable, and eight separate
    # bars both imply otherwise and eat the width the panels need.
    top_fields = [
        (rt, "true correction\n" + r"$\psi_{dp}-\psi_{sp}$"),
        (fields["actual"], "predicted\ncorrection"),
        (fields["actual"] - rt, "prediction error\n(predicted - true)"),
    ]
    top_max = max(float(np.abs(f).max()) for f, _ in top_fields) or 1.0
    bot_max = max(float(np.abs(f).max()) for f in errs.values()) or 1.0

    fig, axes = plt.subplots(2, 4, figsize=(19, 9.5), layout="constrained")

    im = _show_field(axes[0, 0], psi_dp, cmap="jet")
    fig.colorbar(im, ax=axes[0, 0], fraction=0.046, pad=0.04).set_label(r"$\psi$")
    axes[0, 0].set_title(r"$\psi_{dp}$" + "\n(the target field)")

    for ax, (field, title) in zip(axes[0, 1:], top_fields):
        im = _show_field(ax, field, cmap="RdBu_r", vmin=-top_max, vmax=top_max)
        ax.set_title(title)
    fig.colorbar(im, ax=axes[0, 1:].tolist(), fraction=0.046, pad=0.02).set_label(
        r"$\Delta\psi$  (shared scale)"
    )

    for ax, (name, field) in zip(axes[1], errs.items()):
        im = _show_field(ax, field, cmap="RdBu_r", vmin=-bot_max, vmax=bot_max)
        ax.set_title(f"{name}\nimp={ratios[name]:.3f}")
    fig.colorbar(im, ax=axes[1].tolist(), fraction=0.046, pad=0.02).set_label(
        r"residual error  (shared scale)"
    )

    head = "correction breakdown"
    if info:
        head += f"  --  {info}"
    fig.suptitle(
        f"{head}\nrow 1: is the predicted correction right?"
        "     row 2: does applying it help?  (imp < 1 helps)",
        fontsize=13,
    )

    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    else:
        plt.show()
    return ratios


def plot_learning_curve(train_sizes, train_scores, test_scores):
    train_mean, train_std = train_scores.mean(axis=1), train_scores.std(axis=1)
    test_mean, test_std = test_scores.mean(axis=1), test_scores.std(axis=1)

    plt.plot(train_sizes, train_mean, "o-", color=root_blue, label="train")
    plt.fill_between(
        train_sizes, train_mean - train_std, train_mean + train_std,
        color=root_blue, alpha=0.15,
    )
    plt.plot(train_sizes, test_mean, "o-", color=signal_red, label="cv (held-out)")
    plt.fill_between(
        train_sizes, test_mean - test_std, test_mean + test_std,
        color=signal_red, alpha=0.15,
    )
    plt.axhline(0.5, ls="--", color="k", label="chance")
    plt.xlabel("training examples")
    plt.ylabel("accuracy")
    plt.legend()
    plt.tight_layout()
    plt.show()
