from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def visualise_phaseA_data(data: pd.DataFrame):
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
