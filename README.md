# Momentum Smooths the Path to Gradient Equilibrium

This repository contains the code to reproduce all the experiments in _Momentum Smooths the Path to Gradient Equilibrium_.

## Setup

- Install Python 3.15 and the packages listed in `requirements.txt`.
- Set the working directory to the root of the repository.

## Experiments

### Debiasing

- Retrieve observations via `python -m src.data.download_dam_observations`
- Retrieve forecasts via `python -m src.data.download_dam_forecasts`
- Generate results via `python -m src.eval.run_debiasing`
- Compute metrics via `python -m src.eval.compute_debiasing_metrics`
- Generate multigroup results via `python -m src.eval.run_debiasing --multigroup`

### Calibration

- Retrieve data via `python -m src.data.download_stock_prices`
- Compute scores via `python -m src.eval.compute_calibration_scores`
- Generate results via `python -m src.eval.run_calibration`
- Compute metrics via `python -m src.eval.compute_calibration_metrics`

## Figures

Once both experiments are complete, all the figures in the paper can be reproduced as follows. LaTeX is used to match the paper's fonts and spacing, but one can omit `--usetex` on a system without LaTeX.

- Plot via `python -m src.eval.plot_paper --usetex` (figures will be saved to `eval/plots/`)
