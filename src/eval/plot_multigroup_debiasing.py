"""Plot the norm of the average gradient and the smoothness penalty for multigroup debiasing."""

from argparse import ArgumentParser

from matplotlib.lines import Line2D
lazy from matplotlib.axes import Axes

from src.eval.plot_common import GEQ_ERROR_YLIM, draw_paths, draw_smoothness
from src.utils.plot import (
    LEGEND_LINEWIDTH,
    SHARED_LEGEND,
    finish_panel,
    new_panel,
    save_panels,
    set_plt_theme,
)

PANELS = (
    (
        "eval/plots/debiasing-geq_error-multigroup.pdf",
        "eval/plots/debiasing-smoothness_penalty-multigroup.pdf",
    ),
)


def add_legend(ax: Axes, *, separate_gd: bool = False) -> None:
    """Place the legend above the panel."""
    handles, labels = ax.get_legend_handles_labels()
    if separate_gd:
        # Blank entries push heavy ball into the second column
        blank_count = len(handles) - 2
        handles[1:1] = [Line2D([], [], color="none")] * blank_count
        labels[1:1] = [""] * blank_count
    legend = ax.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
        ncols=2 if separate_gd else 1,
        borderaxespad=0.2,
        **SHARED_LEGEND,
    )
    for line in legend.get_lines():
        line.set_linewidth(LEGEND_LINEWIDTH)


def main(usetex: bool) -> None:
    set_plt_theme(usetex)
    geq_error_ax, smoothness_ax = new_panel(), new_panel()
    draw_paths(geq_error_ax, "debiasing", "geq_error", suffix="-multigroup")
    geq_error_ax.set_ylim(*GEQ_ERROR_YLIM["debiasing"])
    draw_smoothness(smoothness_ax, "debiasing", suffix="-multigroup")
    for ax in (geq_error_ax, smoothness_ax):
        finish_panel(ax)

    add_legend(geq_error_ax)
    add_legend(smoothness_ax, separate_gd=True)
    save_panels([[geq_error_ax, smoothness_ax]], PANELS)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--usetex", action="store_true")
    args = parser.parse_args()

    main(**vars(args))
