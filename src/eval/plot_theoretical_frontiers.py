"""Plot the Pareto frontiers for the gradient equilibrium and smoothness bounds."""

from argparse import ArgumentParser

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.layout_engine import ConstrainedLayoutEngine

from src.utils.plot import (
    GD_COLOR,
    HB_COLOR,
    PAD,
    PANEL_WIDTH,
    TEXT_WIDTH,
    save_figure,
    scale_strokes,
    set_plt_theme,
)


def main(usetex: bool) -> None:
    set_plt_theme(usetex)

    s = np.geomspace(2e-3, 10, 4000)
    # Set the radius h and Lipschitz constant L to 1
    gd_bound = 1 + 2 / s
    optimized_hb_bound = np.where(s < 2, 2 * np.sqrt(2 / s), gd_bound)

    width = 0.6 * TEXT_WIDTH
    fig, ax = plt.subplots(
        figsize=(width, width * 4.5 / 8),
        layout=ConstrainedLayoutEngine(w_pad=PAD, h_pad=PAD),
    )
    ax.plot(s, gd_bound, label="GD", color=GD_COLOR)
    ax.plot(s, optimized_hb_bound, label=r"HB (optimized $\beta$)", color=HB_COLOR)
    for beta, linestyle in [(0.8, (0, (5, 10))), (0.9, "--"), (0.95, ":")]:
        hb_bound = 1 / (1 - beta) + 2 * (1 - beta) / s
        ax.plot(
            s,
            hb_bound,
            label=rf"HB ($\beta = {beta}$)",
            linewidth=1.25,
            color="gray",
            linestyle=linestyle,
        )

    ax.set_xlabel(r"Smoothness penalty $s$")
    # Use {} so TeX keeps the usual spacing around the multiplication sign
    ax.set_ylabel(r"GEQ error${}\times T$")
    ax.axvline(2, color="gray", linewidth=0.75)
    shaded_range = [2, s[-1]]
    ax.fill_between(shaded_range, 100, color="lightgray", alpha=0.2)
    ax.fill_between(
        shaded_range,
        100,
        facecolor="none",
        hatch="//",
        alpha=0.1,
        edgecolor="lightgray",
    )
    ax.text(
        np.sqrt(2 * s[-1]),
        55,
        r"$s \geq 2h$",
        ha="center",
        va="center",
        fontsize=plt.rcParams["legend.fontsize"],
    )
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xscale("log")
    # Set the left margin to 5% of the data range on the log scale
    ax.set_xlim(s[0] * (s[0] / s[-1]) ** 0.05, s[-1])
    # Keep the legend just left of the shaded region
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(2, 1),
        bbox_transform=ax.get_xaxis_transform(),
    )
    scale_strokes(fig, PANEL_WIDTH / 8)
    save_figure(fig, "eval/plots/theoretical-frontiers.pdf")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--usetex", action="store_true")
    args = parser.parse_args()

    main(**vars(args))
