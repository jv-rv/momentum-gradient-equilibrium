"""Fit GARCH(1,1) to daily returns and score squared returns against the forecast variance."""

import os
import sys
from argparse import ArgumentParser
from importlib import import_module
from pathlib import Path

from threadpoolctl import ThreadpoolController
from tqdm import tqdm
lazy import numpy as np
lazy from arch import arch_model
lazy from llvmlite.binding import get_host_cpu_features
lazy from numpy.typing import ArrayLike, NDArray

lazy from src.data.stock import load_prices

BLAS_NAMES = {name.lower(): name for name in ("BLIS", "FlexiBLAS", "MKL", "OpenBLAS")}


def fit_garch(
    returns: NDArray[np.integer | np.floating],
    starting_values: NDArray[np.float64] | None,
) -> tuple[NDArray[np.float64], float]:
    """Return the fitted parameters and the one-step-ahead variance forecast.

    Fit the zero-mean GARCH(1,1) model to percentage returns. The forecast gives the variance
    of decimal returns. Use `starting_values` only if the first fit fails to converge.
    """
    model = arch_model(returns * 100, mean="zero", p=1, q=1, dist="normal")
    fit = model.fit(disp="off", show_warning=False)
    if fit.convergence_flag and starting_values is not None:
        fit = model.fit(disp="off", starting_values=starting_values)
    if fit.convergence_flag:
        raise RuntimeError(f"GARCH fit did not converge (code {fit.convergence_flag}).")

    variance = fit.forecast(horizon=1).variance["h.1"].item() / 100**2
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("Forecast variance must be finite and positive.")
    return fit.params.to_numpy(), variance


def compute_scores(returns: ArrayLike, lookback: int) -> list[float]:
    """Return the relative errors `abs(r**2 - variance) / variance` after the initial window.

    Each variance forecast uses the `lookback` returns preceding `r`.
    """
    returns = np.asarray(returns)
    if returns.ndim != 1 or not np.isfinite(returns).all():
        raise ValueError("Returns must be a finite one-dimensional sequence.")
    if not 0 < lookback < len(returns):
        raise ValueError("Lookback must be positive and less than the number of returns.")

    scores = []
    parameters = None
    for t in tqdm(range(lookback, len(returns)), desc="Fitting GARCH models"):
        parameters, variance = fit_garch(returns[t - lookback : t], parameters)
        scores.append(float(abs(returns[t] ** 2 - variance) / variance))
    return scores


def main(stock: str, start: str, end: str, lookback: int) -> None:
    prices = load_prices(stock, start, end)
    open_prices = prices["open"].to_numpy()
    returns = (open_prices[1:] - open_prices[:-1]) / open_prices[:-1]

    # Import arch so the thread limit covers the BLAS libraries used for fitting
    import_module("arch")

    blas = ThreadpoolController().select(user_api="blas")
    with blas.limit(limits=1):
        settings = {
            (lib["internal_api"], lib.get("architecture"), lib["num_threads"])
            for lib in blas.info()
        }
        if settings != {("openblas", "Haswell", 1)}:
            detected = sorted(
                f"{BLAS_NAMES.get(api, api)} (kernel={kernel or 'unknown'}, "
                f"threads={threads if threads is not None else 'unknown'})"
                for api, kernel, threads in settings
            )
            print(
                f"Warning: detected {', '.join(detected)}."
                if detected
                else "Warning: no BLAS library was detected.",
                "The paper's calibration frontier has been reproduced with OpenBLAS "
                "using the Haswell kernel and a single thread. Results may differ.",
                sep="\n",
                file=sys.stderr,
            )
        scores = compute_scores(returns, lookback)

    path = Path(f"eval/results/calibration/{stock}-scores-lookback_{lookback}.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    results = prices[["date"]].iloc[lookback + 1 :].assign(score=scores)
    results.to_csv(path, index=False)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--stock", default="blackberry")
    parser.add_argument("--start", default="1999-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--lookback", type=int, default=1250)
    args = parser.parse_args()

    # To reproduce the calibration frontier, request the Haswell kernel before the lazy
    # imports load OpenBLAS
    features = get_host_cpu_features()
    if features.get("avx2") and features.get("fma"):
        os.environ["OPENBLAS_CORETYPE"] = "Haswell"
    else:
        # Let OpenBLAS choose a compatible kernel even if the environment specifies one
        os.environ.pop("OPENBLAS_CORETYPE", None)
    main(**vars(args))
