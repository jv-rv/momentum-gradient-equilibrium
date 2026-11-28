"""Compute marginal debiasing metrics across step sizes and momentum parameters."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm
lazy from numpy.typing import ArrayLike

from src.data.dam import load_inflows, prepare_debiasing_inputs
from src.utils.metrics import path_metrics
from src.utils.momentum import debias

BETAS = (0, 0.25, 0.5, 0.75, 0.95)
ETAS = np.append(np.geomspace(0.001, 0.04, 300), 0.005)


def run(
    forecasts: ArrayLike,
    responses: ArrayLike,
    groups: ArrayLike,
    beta: float,
    eta: float,
) -> tuple[float, float, float, float]:
    """Return `beta`, `eta`, the gradient equilibrium error, and the smoothness penalty."""
    iterates, gradients = debias(forecasts, responses, groups, eta, beta)
    return beta, eta, *path_metrics(iterates, gradients)


def main(dam: str) -> None:
    forecasts, responses, indicators = prepare_debiasing_inputs(
        load_inflows(dam), multigroup=False
    )
    groups = indicators.to_numpy()
    params = list(product(BETAS, ETAS))
    rows = Parallel(n_jobs=-1)(
        delayed(run)(forecasts, responses, groups, beta, eta)
        for beta, eta in tqdm(params, desc="Computing metrics")
    )

    outdir = Path("eval/results/debiasing")
    outdir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=["beta", "eta", "geq_error", "smoothness_penalty"])
    df.to_csv(outdir / f"{dam}-metrics.csv", index=False)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--dam", default="shasta")
    args = parser.parse_args()

    main(**vars(args))
