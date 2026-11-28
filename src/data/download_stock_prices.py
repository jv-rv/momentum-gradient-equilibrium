"""Download adjusted daily opening prices from Yahoo Finance for whole calendar years."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf


def main(ticker: str, start: str, end: str, skip_if_existing: bool) -> None:
    first, last = pd.Timestamp(start), pd.Timestamp(end)
    if first > last:
        raise ValueError("Start date must not follow end date.")

    stock = "blackberry" if ticker == "BB" else ticker
    path = Path(f"data/{stock}-open_prices-{first.year}_{last.year}.csv")
    if skip_if_existing and path.exists():
        print(f"Skipping {path}: file already exists.")
        return

    df = yf.download(
        ticker,
        start=pd.Timestamp(first.year, 1, 1),
        end=pd.Timestamp(last.year + 1, 1, 1),
        auto_adjust=True,
        progress=False,
        multi_level_index=False,
    )
    if df is None or df.empty:
        raise ValueError("Yahoo Finance returned no prices.")
    df = df[["Open"]].reset_index().rename(columns=str.lower)
    df["date"] = pd.to_datetime(df["date"])
    if df["date"].duplicated().any() or not df["date"].is_monotonic_increasing:
        raise ValueError("Price dates must be unique and increasing.")
    if not df["date"].dt.year.between(first.year, last.year).all():
        raise ValueError("Yahoo Finance returned prices outside the requested years.")
    if not np.isfinite(df["open"].to_numpy()).all() or (df["open"] <= 0).any():
        raise ValueError("Opening prices must be finite and positive.")
    path.parent.mkdir(exist_ok=True)
    df.to_csv(path, index=False)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--ticker", default="BB")
    parser.add_argument("--start", default="1999-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--skip_if_existing", action="store_true")
    args = parser.parse_args()

    main(**vars(args))
