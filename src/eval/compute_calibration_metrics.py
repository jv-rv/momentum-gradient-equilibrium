"""Compute calibration metrics across step sizes and momentum parameters."""

from argparse import ArgumentParser
from itertools import product

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data.stock import CALIBRATION_DIR, load_scores
from src.utils.metrics import path_metrics
from src.utils.momentum import calibrate_from_ranks, score_ranks

BETAS = (0, 0.25, 0.5, 0.75, 0.95)
ETAS = np.append(np.geomspace(1e-6, 0.001, 300), 0.005)


def main(
    stock: str,
    start: str,
    end: str,
    alpha: float,
    lookback: int,
) -> None:
    scores, _ = load_scores(stock, start, end, lookback)
    ranks = score_ranks(scores, lookback)
    params = list(product(BETAS, ETAS))
    rows = []
    for beta, eta in tqdm(params, desc="Computing metrics"):
        iterates, gradients = calibrate_from_ranks(ranks, alpha, eta, beta)
        rows.append((beta, eta, *path_metrics(iterates, gradients)))

    df = pd.DataFrame(rows, columns=["beta", "eta", "geq_error", "smoothness_penalty"])
    df.to_csv(CALIBRATION_DIR / f"{stock}-metrics.csv", index=False)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--stock", default="blackberry")
    parser.add_argument("--start", default="1999-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--lookback", type=int, default=1250)
    args = parser.parse_args()

    main(**vars(args))
