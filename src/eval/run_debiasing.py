"""Debias forecasts with gradient descent and heavy ball."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.data.dam import FORECAST_TIME_COLUMNS, load_inflows, prepare_debiasing_inputs
from src.utils.momentum import debias, validate_step


def main(
    dam: str,
    multigroup: bool,
    gd_etas: list[float],
    hb_eta: float,
    betas: list[float],
) -> None:
    runs = [(eta, 0) for eta in gd_etas] + [(hb_eta, beta) for beta in betas]
    for eta, beta in runs:
        validate_step(eta, beta)
    data = load_inflows(dam)
    forecasts, responses, indicators = prepare_debiasing_inputs(data, multigroup)
    groups = np.ascontiguousarray(indicators, dtype=np.float64)
    column_suffixes = (
        [f"_month_{month:02d}" for month in indicators.columns] if multigroup else [""]
    )
    file_suffix = "-multigroup" if multigroup else ""
    outdir = Path("eval/results/debiasing")
    outdir.mkdir(parents=True, exist_ok=True)
    timestamps = data.reset_index()[FORECAST_TIME_COLUMNS].astype(str)
    for eta, beta in tqdm(runs, desc="Debiasing"):
        iterates, gradients = debias(forecasts, responses, groups, eta, beta)
        df = timestamps.copy(deep=False)
        df[[f"theta{suffix}" for suffix in column_suffixes]] = iterates
        df[[f"grad{suffix}" for suffix in column_suffixes]] = gradients
        name = "gd" if beta == 0 else f"hb_{beta}"
        df.to_csv(outdir / f"{dam}-eta_{eta}-{name}{file_suffix}.csv", index=False)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--dam", default="shasta")
    parser.add_argument("--multigroup", action="store_true")
    parser.add_argument("--gd_etas", nargs="+", type=float, default=[0.001, 0.005])
    parser.add_argument("--hb_eta", type=float, default=0.005)
    parser.add_argument("--betas", nargs="+", type=float, default=[0.25, 0.5, 0.75, 0.95])
    args = parser.parse_args()

    main(**vars(args))
