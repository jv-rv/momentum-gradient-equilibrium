"""Plot the smoothness penalty over time and against the norm of the average gradient."""

from argparse import ArgumentParser

from src.eval.plot_common import EXPERIMENTS, draw_frontiers, draw_smoothness
from src.utils.plot import (
    finish_panel,
    new_panel,
    save_legend,
    save_panels,
    set_plt_theme,
)

LEGEND = "eval/plots/momentum-legend.pdf"
PANELS = (
    (
        "eval/plots/calibration-smoothness_penalty.pdf",
        "eval/plots/debiasing-smoothness_penalty.pdf",
    ),
    ("eval/plots/calibration-frontiers.pdf", "eval/plots/debiasing-frontiers.pdf"),
)


def main(usetex: bool) -> None:
    set_plt_theme(usetex)
    grid = [[new_panel() for _ in EXPERIMENTS] for _ in PANELS]
    for column, experiment in enumerate(EXPERIMENTS):
        draw_smoothness(grid[0][column], experiment)
        draw_frontiers(grid[1][column], experiment)
    for row in grid:
        for ax in row:
            finish_panel(ax)
    grid[0][0].ticklabel_format(axis="y", scilimits=(-4, -4))  # Show ticks in units of 10^-4

    save_legend(*grid[0][0].get_legend_handles_labels(), LEGEND)
    save_panels(grid, PANELS)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--usetex", action="store_true")
    args = parser.parse_args()

    main(**vars(args))
