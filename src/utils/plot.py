"""Format and save figures at their printed size."""

import re
from pathlib import Path
from typing import override
lazy from collections.abc import Sequence

import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from matplotlib.transforms import offset_copy
lazy from matplotlib.artist import Artist
lazy from matplotlib.axes import Axes
lazy from matplotlib.axis import Axis
lazy from matplotlib.figure import Figure

# Convert the paper's text width from TeX points to inches so two panels fit without scaling
TEXT_WIDTH = 472.03 / 72.27
PANEL_WIDTH = TEXT_WIDTH / 2
PLOT_HEIGHT = 1.53
LEGEND_HEIGHT = 0.22
PAD = 2.5 / 72
LEGEND_LINEWIDTH = 1.0

SHARED_LEGEND = {
    "frameon": False,
    "handlelength": 2,
    "handletextpad": 0.5,
    "columnspacing": 1.5,
}

GD_COLOR = "black"
SMALL_STEP_GD_COLOR = "#000080"
HB_COLOR = "#fca311"
# Heavy ball colors for `beta` values of 0.25, 0.5, 0.75, and 0.95
HB_COLORS = ("#47423d", "#83632e", "#c08320", HB_COLOR)


class ThousandsFormatter(ScalarFormatter):
    """Tick formatter that groups thousands with commas."""

    @override
    def __call__(self, x: float, pos: int | None = None) -> str:
        integer, point, fraction = super().__call__(x, pos).partition(".")
        # Braces suppress the space after a comma in TeX math mode
        separator = "{,}" if integer.startswith("$") else ","
        integer = re.sub(r"(?<=\d)(?=(?:\d{3})+\b)", separator, integer)
        return integer + point + fraction


def new_panel() -> Axes:
    """Create a panel for `save_panels`."""
    fig = plt.figure(figsize=(PANEL_WIDTH, PLOT_HEIGHT + 1))
    return fig.add_axes((0.2, 0.2, 0.6, 0.6))


def finish_panel(ax: Axes) -> None:
    """Set the ticks and scale lines and markers from an 8-inch panel to print size."""
    scale_strokes(_figure(ax), PANEL_WIDTH / 8)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
        axis.set_major_formatter(ThousandsFormatter())


def _figure(ax: Axes) -> Figure:
    """Return the top-level figure containing `ax`."""
    fig = ax.get_figure(root=True)
    if fig is None:
        raise ValueError("Axes must belong to a figure.")
    return fig


def _label_offset(ax: Axes, axis: Axis) -> float:
    """Return the distance in inches from the axis label to the edge of the plot."""
    x, y = axis.label.get_transform().transform(axis.label.get_position())
    distance = ax.bbox.x0 - x if axis is ax.yaxis else ax.bbox.y0 - y
    return float(distance / _figure(ax).dpi)


def _align_labels(grid: Sequence[Sequence[Axes]]) -> None:
    """Align y-labels by column and x-labels by row."""
    for row in grid:
        for ax in row:
            _figure(ax).canvas.draw()
    for column in zip(*grid, strict=True):
        offset = max(_label_offset(ax, ax.yaxis) for ax in column)
        for ax in column:
            shift = offset_copy(ax.transAxes, _figure(ax), x=-offset)
            ax.yaxis.set_label_coords(0, 0.5, transform=shift)
    for row in grid:
        offset = max(_label_offset(ax, ax.xaxis) for ax in row)
        for ax in row:
            shift = offset_copy(ax.transAxes, _figure(ax), y=-offset)
            ax.xaxis.set_label_coords(0.5, 0, transform=shift)


def _margins(ax: Axes) -> tuple[float, float, float, float]:
    """Return the left, right, top, and bottom margins in inches."""
    fig = _figure(ax)
    fig.canvas.draw()
    content = fig.get_tightbbox()
    box_inches = ax.bbox.transformed(fig.dpi_scale_trans.inverted())
    return (
        box_inches.x0 - content.x0,
        content.x1 - box_inches.x1,
        content.y1 - box_inches.y1,
        box_inches.y0 - content.y0,
    )


def save_panels(grid: Sequence[Sequence[Axes]], paths: Sequence[Sequence[str]]) -> None:
    """Save each panel as a PDF with aligned labels and equally sized plot areas."""
    _align_labels(grid)
    margins = [[_margins(ax) for ax in row] for row in grid]
    left = [max(m[0] for m in column) for column in zip(*margins, strict=True)]
    right = [max(m[1] for m in column) for column in zip(*margins, strict=True)]
    usable = PANEL_WIDTH - 2 * PAD
    width = usable - max(lm + rm for lm, rm in zip(left, right, strict=True))
    for row, row_margins, row_paths in zip(grid, margins, paths, strict=True):
        top = max(m[2] for m in row_margins)
        bottom = max(m[3] for m in row_margins)
        height = PLOT_HEIGHT + top + bottom + 2 * PAD
        for column, (ax, path) in enumerate(zip(row, row_paths, strict=True)):
            spare = usable - width - left[column] - right[column]
            # Leave any spare width between columns
            x0 = PAD + left[column] + (spare if column else 0)
            fig = _figure(ax)
            fig.set_size_inches(PANEL_WIDTH, height)
            ax.set_position(
                (
                    x0 / PANEL_WIDTH,
                    (PAD + bottom) / height,
                    width / PANEL_WIDTH,
                    PLOT_HEIGHT / height,
                )
            )
            fig.canvas.draw()
            content = fig.get_tightbbox()
            if (
                min(content.x0, content.y0) < 0
                or content.x1 > PANEL_WIDTH
                or content.y1 > height
            ):
                raise ValueError(f"{path}: content extends past the panel edge.")
            save_figure(fig, path)


def save_legend(handles: list[Artist], labels: list[str], path: str) -> None:
    """Save a centered, one-row legend on a page as wide as the text."""
    fig = plt.figure(figsize=(TEXT_WIDTH, LEGEND_HEIGHT))
    legend = fig.legend(handles, labels, loc="center", ncols=len(handles), **SHARED_LEGEND)
    for line in legend.get_lines():
        line.set_linewidth(LEGEND_LINEWIDTH)
    save_figure(fig, path)


def scale_strokes(fig: Figure, scale: float) -> None:
    """Scale line widths and marker sizes for the printed figure."""
    for ax in fig.axes:
        legend = ax.get_legend()
        for line in [*ax.lines, *(legend.get_lines() if legend else [])]:
            line.set_linewidth(line.get_linewidth() * scale)
            line.set_markersize(line.get_markersize() * scale)
            line.set_markeredgewidth(line.get_markeredgewidth() * scale)
        for artist in [*ax.spines.values(), *ax.patches]:
            artist.set_linewidth(artist.get_linewidth() * scale)
        if legend:
            frame = legend.get_frame()
            frame.set_linewidth(frame.get_linewidth() * scale)
            # Thicken only solid legend lines to preserve the dash lengths
            for line in legend.get_lines():
                if line.get_linestyle() == "-":
                    line.set_linewidth(max(line.get_linewidth(), LEGEND_LINEWIDTH))


def save_figure(fig: Figure, path: str) -> None:
    """Save the PDF without a creation date and close the figure."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def set_plt_theme(usetex: bool) -> None:
    """Apply the paper's plot style."""
    plt.style.use("default")
    point = 72.27 / 72 if usetex else 1  # Convert PDF points to TeX points
    plt.rcParams.update(
        {
            "axes.linewidth": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": cycler("color", HB_COLORS),
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.minor.size": 0,
            "ytick.minor.size": 0,
            "xtick.color": "gray",
            "ytick.color": "gray",
            "lines.linewidth": 1.75,
            "font.size": 9 * point,
            "axes.labelsize": 9 * point,
            "xtick.labelsize": 7 * point,
            "ytick.labelsize": 7 * point,
            "legend.fontsize": 8 * point,
            "axes.labelpad": 2,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "text.usetex": usetex,
        }
    )
    if usetex:
        # Load Times through newtxtext so the math font stays Computer Modern
        plt.rcParams.update(
            {
                "font.family": "serif",
                "font.serif": ["Computer Modern Roman"],
                "text.latex.preamble": (
                    r"\usepackage[T1]{fontenc}\usepackage{newtxtext}\usepackage{amsmath}"
                ),
            }
        )
    else:
        plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix"})
