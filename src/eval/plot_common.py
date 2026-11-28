"""Load and plot experiment results."""

lazy from collections.abc import Iterable

import numpy as np
import pandas as pd
lazy from matplotlib.axes import Axes
lazy from numpy.typing import NDArray

from src.data.dam import FORECAST_TIME_COLUMNS
from src.utils.metrics import second_difference_norms
from src.utils.plot import GD_COLOR, HB_COLOR, SMALL_STEP_GD_COLOR

# Dataset and number of initial steps omitted from the time-series plots
EXPERIMENTS = {"calibration": ("blackberry", 0), "debiasing": ("shasta", 400)}

AXIS_LABELS = {
    "iterates": {"xlabel": r"$t$", "ylabel": "Iterate"},
    "geq_error": {"xlabel": r"$T$", "ylabel": "Norm of average gradient"},
    "smoothness_penalty": {"xlabel": r"$T$", "ylabel": "Smoothness penalty"},
}

# Step size, momentum parameter, and color for each path
PATHS = (
    (0.005, 0, GD_COLOR),
    (0.001, 0, SMALL_STEP_GD_COLOR),
    (0.005, 0.95, HB_COLOR),
)
PLOT_BETAS = (0, 0.25, 0.5, 0.75, 0.95)
GEQ_ERROR_YLIM = {"calibration": (-0.005, 0.10), "debiasing": (-40, 800)}

ETA = 0.005


def _read_path(experiment: str, eta: float, beta: float, suffix: str) -> pd.DataFrame:
    """Load one gradient descent or heavy ball run."""
    dataset, _ = EXPERIMENTS[experiment]
    method = "gd" if beta == 0 else f"hb_{beta}"
    return pd.read_csv(f"eval/results/{experiment}/{dataset}-eta_{eta}-{method}{suffix}.csv")


def _path_arrays(
    df: pd.DataFrame,
) -> tuple[NDArray[np.number], NDArray[np.number]]:
    """Return the iterates and gradients in coordinate order."""
    theta_columns = sorted(df.filter(regex=r"^theta(?:_month_[0-9]{2})?$").columns)
    grad_columns = [f"grad{column.removeprefix('theta')}" for column in theta_columns]
    if not theta_columns or set(grad_columns) != set(
        df.filter(regex=r"^grad(?:_month_[0-9]{2})?$")
    ):
        raise ValueError("Expected a gradient column for each iterate coordinate.")

    iterates = df[theta_columns].to_numpy()
    gradients = df[grad_columns].to_numpy()
    if not all(np.issubdtype(array.dtype, np.number) for array in (iterates, gradients)):
        raise ValueError("Iterates and gradients must be numeric.")
    return iterates, gradients


def cummean(values: NDArray[np.number]) -> NDArray[np.number]:
    """Return the cumulative mean of each column."""
    values = values.reshape(len(values), -1)
    return np.cumsum(values, axis=0) / np.arange(1, len(values) + 1)[:, np.newaxis]


def over_time(
    experiment: str,
    quantity: str,
    iterates: NDArray[np.number],
    gradients: NDArray[np.number],
) -> tuple[NDArray[np.intp], NDArray[np.number]]:
    """Return the time steps and values to plot.

    Both metrics include all steps so far, even those hidden from the plot. The smoothness
    penalty starts at step 3, the first step with a second difference.
    """
    match quantity:
        case "iterates":
            values, start = iterates, 1
        case "geq_error":
            values, start = np.linalg.norm(cummean(gradients), axis=1), 1
        case "smoothness_penalty":
            values, start = cummean(second_difference_norms(iterates)).ravel(), 3
        case _:
            raise ValueError(f"Unknown plot quantity: {quantity}.")
    _, steps_to_skip = EXPERIMENTS[experiment]
    times = np.arange(start, start + len(values))
    keep = times > steps_to_skip
    return times[keep], values[keep]


def set_time_axes(
    ax: Axes,
    experiment: str,
    quantity: str,
    length: int,
) -> None:
    """Label the axes and limit the time range to avoid crowding in the debiasing plots."""
    _, steps_to_skip = EXPERIMENTS[experiment]
    end = 15000 if experiment == "debiasing" else length
    start = steps_to_skip + 1 if steps_to_skip else 0
    ax.set_xlim(start - 0.05 * (end - start), end)
    ax.set(**AXIS_LABELS[quantity])


def make_label(beta: float, eta: float | None = None) -> str:
    """Return the legend label for gradient descent or heavy ball."""
    name = "GD" if beta == 0 else "HB"
    if eta is not None:
        return rf"{name} ($\eta = {eta}$)"
    return name if beta == 0 else rf"{name} ($\beta = {beta}$)"


def _draw_comparison(
    ax: Axes,
    experiment: str,
    quantity: str,
    suffix: str,
    curves: Iterable[tuple[float, float, str | None, str]],
    linewidth: float,
) -> None:
    """Plot the runs together and raise an error if their timestamps differ."""
    columns = ["date"] if experiment == "calibration" else FORECAST_TIME_COLUMNS
    reference = None
    for eta, beta, color, label in curves:
        df = _read_path(experiment, eta, beta, suffix)
        identity = df[columns]
        if reference is None:
            reference = identity
            set_time_axes(ax, experiment, quantity, len(df))
        elif not identity.equals(reference):
            raise ValueError(f"Timestamps differ for eta={eta}, beta={beta}.")
        iterates, gradients = _path_arrays(df)
        times, values = over_time(experiment, quantity, iterates, gradients)
        ax.plot(times, values, linewidth=linewidth, color=color, label=label)


def draw_paths(ax: Axes, experiment: str, quantity: str, suffix: str = "") -> None:
    """Plot gradient descent and heavy ball paths."""
    curves = [(eta, beta, color, make_label(beta, eta)) for eta, beta, color in PATHS]
    _draw_comparison(ax, experiment, quantity, suffix, curves, 0.75)


def draw_smoothness(ax: Axes, experiment: str, suffix: str = "") -> None:
    """Draw the smoothness penalty over time for each momentum parameter."""
    curves = [
        (ETA, beta, GD_COLOR if beta == 0 else None, make_label(beta)) for beta in PLOT_BETAS
    ]
    _draw_comparison(ax, experiment, "smoothness_penalty", suffix, curves, 2.5)


def pareto_frontier(df: pd.DataFrame) -> pd.DataFrame:
    """Return the rows on the Pareto frontier.

    Discard a row if another has a smaller value for one metric and no larger value for the
    other. When rows tie on both metrics, prefer the smallest step size.
    """
    ordered = df.sort_values(["geq_error", "smoothness_penalty", "eta"])
    ordered = ordered.drop_duplicates("geq_error")
    best_before = ordered["smoothness_penalty"].cummin().shift(fill_value=float("inf"))
    return ordered[ordered["smoothness_penalty"] < best_before]


def draw_frontiers(ax: Axes, experiment: str) -> None:
    """Plot the Pareto frontier for each momentum parameter."""
    dataset, _ = EXPERIMENTS[experiment]
    df = pd.read_csv(f"eval/results/{experiment}/{dataset}-metrics.csv")
    df = df[df["beta"].isin(PLOT_BETAS)]
    for beta in PLOT_BETAS:
        frontier = pareto_frontier(df[df["beta"] == beta])
        if frontier.empty:
            raise ValueError(f"No {experiment} frontier points for beta={beta}.")
        ax.plot(
            frontier["geq_error"],
            frontier["smoothness_penalty"],
            linewidth=2.5,
            marker="o",
            markersize=4,
            markeredgecolor="white",
            markeredgewidth=0.5,
            color=GD_COLOR if beta == 0 else None,
            label=make_label(beta),
        )

    ax.set(xlabel="Norm of average gradient", ylabel="Smoothness penalty")
    xmax = df["geq_error"].max()
    ax.set_xlim(-0.05 * xmax, xmax)
