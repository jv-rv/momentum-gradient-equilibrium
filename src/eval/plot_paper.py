"""Generate all figures."""

from argparse import ArgumentParser

from src.eval import (
    plot_asymmetric_squared_losses,
    plot_iterates_and_geq_error,
    plot_multigroup_debiasing,
    plot_smoothness_and_frontiers,
    plot_theoretical_frontiers,
)


def main(usetex: bool) -> None:
    plot_iterates_and_geq_error.main(usetex)
    plot_theoretical_frontiers.main(usetex)
    plot_smoothness_and_frontiers.main(usetex)
    plot_asymmetric_squared_losses.main(usetex)
    plot_multigroup_debiasing.main(usetex)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--usetex", action="store_true")
    main(parser.parse_args().usetex)
