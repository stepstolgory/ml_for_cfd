from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# NOTE: seaborn is imported lazily inside the functions that use it (the SVC /
# phase-plot helpers) so that importing this module for plot_loss_curves alone
# -- e.g. from cfd_resnet.py on ARCHER2 -- does not require seaborn to be present.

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
