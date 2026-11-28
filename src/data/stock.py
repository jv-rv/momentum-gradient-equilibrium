"""Read daily stock prices and calibration scores."""

from pathlib import Path

import pandas as pd
lazy import numpy as np
lazy from numpy.typing import NDArray

CALIBRATION_DIR = Path("eval/results/calibration")


def load_prices(stock: str, start: str, end: str) -> pd.DataFrame:
    """Load daily opening prices from `start` through `end`, inclusive."""
    first, last = pd.Timestamp(start), pd.Timestamp(end)
    if first > last:
        raise ValueError("Start date must not follow end date.")
    prices = pd.read_csv(f"data/{stock}-open_prices-{first.year}_{last.year}.csv")
    dates = pd.to_datetime(prices["date"])
    return prices.loc[dates.between(first, last)].reset_index(drop=True)


def load_scores(
    stock: str,
    start: str,
    end: str,
    lookback: int,
) -> tuple[NDArray[np.integer | np.floating], NDArray[np.datetime64 | np.object_]]:
    """Return scores and dates aligned with returns after the initial `lookback` window."""
    prices = load_prices(stock, start, end)
    scores = pd.read_csv(f"eval/results/calibration/{stock}-scores-lookback_{lookback}.csv")
    return_dates = pd.to_datetime(prices["date"].iloc[1:])
    score_dates = pd.to_datetime(scores["date"])
    if not 0 < lookback < len(return_dates):
        raise ValueError("Lookback must be positive and less than the number of returns.")
    if not return_dates.iloc[lookback:].reset_index(drop=True).equals(score_dates):
        raise ValueError("Score dates do not match return dates.")
    values = scores["score"].to_numpy()
    if not pd.api.types.is_any_real_numeric_dtype(values.dtype):
        raise ValueError("Scores must be real numbers.")
    return values, score_dates.to_numpy()
