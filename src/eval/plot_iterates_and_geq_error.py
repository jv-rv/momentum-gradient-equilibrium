"""Plot the iterates and the norm of the average gradient in both experiments."""

from argparse import ArgumentParser

import numpy as np
from matplotlib.path import Path
from matplotlib.transforms import Bbox
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
lazy from matplotlib.axes import Axes

from src.eval.plot_common import EXPERIMENTS, GEQ_ERROR_YLIM, draw_paths
from src.utils.plot import (
    finish_panel,
    new_panel,
    save_legend,
    save_panels,
    set_plt_theme,
)

ITERATE_YLIM = {"calibration": (0.005, 0.155), "debiasing": (-3400, 2600)}
# Window in data coordinates (xmin, xmax, ymin, ymax)
# Inset in axes coordinates (left, bottom, width, height)
ZOOMS = {
    "calibration": ((1600, 2200, 0.084, 0.140), (0.33, 0.01, 0.34, 0.34)),
    "debiasing": ((10800, 12200, -400, 600), (0.54, 0.01, 0.34, 0.34)),
}
LEGEND = "eval/plots/step_size-legend.pdf"
PANELS = (
    ("eval/plots/calibration-iterates.pdf", "eval/plots/debiasing-iterates.pdf"),
    ("eval/plots/calibration-geq_error.pdf", "eval/plots/debiasing-geq_error.pdf"),
)


def add_zoom(ax: Axes, experiment: str) -> None:
    """Show the selected part of the paths in an inset."""
    (x1, x2, y1, y2), bounds = ZOOMS[experiment]
    for line in ax.lines:
        xy = np.asarray(line.get_xydata())
        x, y = xy.T
        within = y[(x1 <= x) & (x <= x2)]
        if within.min() < y1 or within.max() > y2:
            raise ValueError(f"The {experiment} zoom window cuts off a path.")
        path = Path(ax.transLimits.transform(xy))
        if path.intersects_bbox(Bbox.from_bounds(*bounds), filled=False):
            raise ValueError(f"The {experiment} inset covers a path.")

    inset = inset_axes(
        ax,
        width="100%",
        height="100%",
        loc="center",
        bbox_to_anchor=bounds,
        bbox_transform=ax.transAxes,
    )
    for line in ax.lines:
        inset.plot(*line.get_data(), color=line.get_color())
    inset.set(xlim=(x1, x2), ylim=(y1, y2), xticks=[], yticks=[])
    for spine in inset.spines.values():
        spine.set_visible(True)

    # Join the upper corners of the inset to the lower corners of the window
    _, left, right = mark_inset(ax, inset, loc1=2, loc2=1, edgecolor="0.5")
    left.loc2, right.loc2 = 3, 4


def main(usetex: bool) -> None:
    set_plt_theme(usetex)
    grid = [[new_panel() for _ in EXPERIMENTS] for _ in PANELS]
    for column, experiment in enumerate(EXPERIMENTS):
        iterate_ax, geq_error_ax = grid[0][column], grid[1][column]
        draw_paths(iterate_ax, experiment, "iterates")
        iterate_ax.set_ylim(*ITERATE_YLIM[experiment])
        add_zoom(iterate_ax, experiment)
        draw_paths(geq_error_ax, experiment, "geq_error")
        geq_error_ax.set_ylim(*GEQ_ERROR_YLIM[experiment])
    for row in grid:
        for ax in row:
            finish_panel(ax)

    save_legend(*grid[0][0].get_legend_handles_labels(), LEGEND)
    save_panels(grid, PANELS)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--usetex", action="store_true")
    args = parser.parse_args()

    main(**vars(args))
