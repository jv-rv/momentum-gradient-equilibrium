"""Momentum methods for debiasing and calibration."""

import numpy as np
from numba import njit
from numba.extending import register_jitable
lazy from numpy.typing import ArrayLike, NDArray

type ScoreRanks = np.ndarray[tuple[int, int], np.dtype[np.intp]]


@register_jitable
def validate_step(eta: float, beta: float) -> None:
    """Require a finite positive step size and a momentum parameter in [0, 1)."""
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError("The step size must be finite and positive.")
    if not 0 <= beta < 1:
        raise ValueError("The momentum parameter beta must lie in [0, 1).")


def debias(
    forecasts: ArrayLike,
    responses: ArrayLike,
    groups: ArrayLike,
    eta: float,
    beta: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the heavy ball iterates and gradients for forecast debiasing.

    Both arrays have one row per round and one column per group. The update weights the current
    gradient by `(1 - beta) * eta`. With `beta = 0`, it reduces to gradient descent with step
    size `eta`. With momentum, a group's adjustment can change even on rounds with no
    observation from that group.
    """
    validate_step(eta, beta)
    f = np.ascontiguousarray(forecasts, dtype=np.float64)
    z = np.ascontiguousarray(responses, dtype=np.float64)
    w = np.ascontiguousarray(groups, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] == 0:
        raise ValueError("Group indicators need one row per step and at least one column.")
    T = len(w)
    if f.shape not in ((T,), (T, 1)) or z.shape not in ((T,), (T, 1)):
        raise ValueError("Provide one forecast and one response per row of group indicators.")
    if not (np.isfinite(f).all() and np.isfinite(z).all() and np.isfinite(w).all()):
        raise ValueError("Forecasts, responses, and group indicators must be finite.")
    iterates, gradients = _debias(f.ravel(), z.ravel(), w, eta, beta)
    if not (np.isfinite(iterates).all() and np.isfinite(gradients).all()):
        raise FloatingPointError(f"Nonfinite iterates or gradients for {eta=}, {beta=}.")
    return iterates, gradients


@njit(cache=True)
def _debias(
    f: NDArray[np.float64],
    z: NDArray[np.float64],
    w: NDArray[np.float64],
    eta: float,
    beta: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return iterates and gradients for forecasts `f`, responses `z`, and indicators `w`."""
    T, d = w.shape
    iterates = np.zeros((T, d))
    gradients = np.zeros((T, d))
    delta_theta = np.zeros(d)

    for t in range(T):
        gradients[t] = w[t] * (f[t] + np.dot(w[t], iterates[t]) - z[t])
        if t == T - 1:
            break

        delta_theta = beta * delta_theta - (1.0 - beta) * eta * gradients[t]
        iterates[t + 1] = iterates[t] + delta_theta

    return iterates, gradients


def score_ranks(
    scores: ArrayLike,
    lookback: int,
) -> ScoreRanks:
    """Return one row per score after the first, using up to `lookback` preceding scores.

    The first column counts strictly smaller scores in the window. The second gives its size.
    """
    scores = np.asarray(scores)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Scores must be a finite one-dimensional sequence.")
    if lookback < 1:
        raise ValueError("Lookback must be positive.")
    if len(scores) < 2:
        raise ValueError("Calibration requires at least two scores.")

    rounds = range(1, len(scores))
    ranks = np.empty((len(rounds), 2), dtype=np.intp)
    for t in rounds:
        history = scores[max(0, t - lookback) : t]
        ranks[t - 1] = np.count_nonzero(history < scores[t]), len(history)
    return ranks


@njit(cache=True)
def calibrate_from_ranks(
    ranks: ScoreRanks,
    alpha: float,
    eta: float,
    beta: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return calibration iterates and gradients for the ranks from `score_ranks`.

    The gradient is `1 - alpha` when the response falls outside its prediction interval and
    `-alpha` otherwise.
    """
    if not 0 <= alpha <= 1:
        raise ValueError("The error level alpha must lie in [0, 1].")
    validate_step(eta, beta)

    iterates = np.empty(len(ranks))
    gradients = np.empty(len(ranks))
    theta_prev = theta = alpha
    for t, (n_lower, n) in enumerate(ranks):
        iterates[t] = theta
        q = 1 - theta
        # For 0 < q < 1, the score exceeds the empirical quantile if at least ceil(n * q) scores
        # in the window are smaller. The quantile is -inf for q <= 0 and +inf for q >= 1.
        error = q <= 0 or (q < 1 and n * q <= n_lower)
        gradients[t] = error - alpha
        theta_prev, theta = (
            theta,
            theta - (1 - beta) * eta * gradients[t] + beta * (theta - theta_prev),
        )
    return iterates, gradients
