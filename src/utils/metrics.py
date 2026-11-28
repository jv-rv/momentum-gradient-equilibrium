"""Compute the gradient equilibrium error and the smoothness penalty."""

import numpy as np
lazy from numpy.typing import ArrayLike, NDArray


def second_difference_norms(sequence: ArrayLike) -> NDArray[np.float64]:
    """Return the Euclidean norm of each second difference."""
    x = np.asarray(sequence, dtype=np.float64)
    x = x.reshape(len(x), -1)
    return np.linalg.norm(x[2:] - 2 * x[1:-1] + x[:-2], axis=1)


def path_metrics(
    iterates: NDArray[np.integer | np.floating],
    gradients: NDArray[np.number],
) -> tuple[float, float]:
    """Return the gradient equilibrium error and smoothness penalty over the full path.

    The error is the norm of the average gradient. The penalty averages the Euclidean norms of
    the second differences of the iterates.
    """
    if len(iterates) != len(gradients):
        raise ValueError("Iterates and gradients must have the same number of steps.")
    if len(iterates) < 3:
        raise ValueError("The smoothness penalty requires at least three iterates.")
    return (
        float(np.linalg.norm(gradients.mean(axis=0))),
        float(second_difference_norms(iterates).mean()),
    )
