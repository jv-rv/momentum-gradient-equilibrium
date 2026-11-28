"""Calibrate prediction intervals for squared returns with gradient descent and heavy ball."""

from argparse import ArgumentParser

import pandas as pd

from src.data.stock import CALIBRATION_DIR, load_scores
from src.utils.momentum import calibrate_from_ranks, score_ranks, validate_step


def main(
    stock: str,
    start: str,
    end: str,
    alpha: float,
    lookback: int,
    gd_etas: list[float],
    hb_eta: float,
    betas: list[float],
) -> None:
    runs = [(eta, 0) for eta in gd_etas] + [(hb_eta, beta) for beta in betas]
    for eta, beta in runs:
        validate_step(eta, beta)
    scores, dates = load_scores(stock, start, end, lookback)
    ranks = score_ranks(scores, lookback)
    for eta, beta in runs:
        iterates, gradients = calibrate_from_ranks(ranks, alpha, eta, beta)
        df = pd.DataFrame({"date": dates[1:], "theta": iterates, "grad": gradients})
        method = "gd" if beta == 0 else f"hb_{beta}"
        df.to_csv(CALIBRATION_DIR / f"{stock}-eta_{eta}-{method}.csv", index=False)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--stock", default="blackberry")
    parser.add_argument("--start", default="1999-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--lookback", type=int, default=1250)
    parser.add_argument("--gd_etas", nargs="+", type=float, default=[0.001, 0.005])
    parser.add_argument("--hb_eta", type=float, default=0.005)
    parser.add_argument("--betas", nargs="+", type=float, default=[0.25, 0.5, 0.75, 0.95])
    args = parser.parse_args()

    main(**vars(args))
