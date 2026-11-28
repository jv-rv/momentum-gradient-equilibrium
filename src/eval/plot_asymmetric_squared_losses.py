"""Plot iterate magnitudes for heavy ball and gradient descent on asymmetric squared losses."""

from argparse import ArgumentParser

import numpy as np
lazy from numpy.typing import NDArray

from src.utils.plot import (
    GD_COLOR,
    HB_COLOR,
    finish_panel,
    new_panel,
    save_panels,
    set_plt_theme,
)

ETA = 0.9
THETA_1 = 1.0
NITER = 250
L, MU = 1.0, 0.1
BETAS = (0.9, 0)
PANELS = (("eval/plots/swing-heavy_ball.pdf", "eval/plots/swing-gradient_descent.pdf"),)


def simulate_sequence(
    eta: float,
    beta: float,
    niter: int,
    theta_1: float,
    L: float,
    mu: float,
) -> NDArray[np.float64]:
    """Return the heavy ball iterates starting at `theta_1`.

    Use curvature `L` when the iterate and momentum have the same sign, treating zero
    momentum as positive. Use `mu` otherwise.
    """
    theta = np.zeros(niter + 1)
    theta[0] = theta_1
    m = 0.0

    for t in range(niter):
        sign = 1 if m >= 0 else -1
        g = theta[t] * (L if sign * theta[t] > 0 else mu)
        m = beta * m + (1 - beta) * g
        theta[t + 1] = theta[t] - eta * m

    return theta


def main(usetex: bool) -> None:
    set_plt_theme(usetex)
    row = [new_panel() for _ in BETAS]
    for ax, beta in zip(row, BETAS, strict=True):
        theta = simulate_sequence(ETA, beta, NITER, THETA_1, L, MU)
        color = GD_COLOR if beta == 0 else HB_COLOR
        t = np.arange(1, len(theta) + 1)
        ax.plot(t, np.abs(theta), marker="o", linewidth=2, color=color)
        ax.set_xlabel(r"$t$")
        ax.set_ylabel(r"$|\theta_t|$")
        finish_panel(ax)
    save_panels([row], PANELS)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--usetex", action="store_true")
    args = parser.parse_args()

    main(**vars(args))
