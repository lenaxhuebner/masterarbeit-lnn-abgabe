"""Command-line entry point for the toy-dataset visualizations."""

import argparse
from pathlib import Path

from . import (
    main,
    plot_fixed_duration_datasets,
    plot_frequency_datasets,
    plot_frequency_irregularity_sweep,
    plot_time_critical_datasets,
)


parser = argparse.ArgumentParser()
parser.add_argument(
    "--fixed-duration-only",
    action="store_true",
    help="Create only the plots for the 3-second datasets.",
)
parser.add_argument(
    "--frequency-only",
    action="store_true",
    help="Create only the plot for the sine-frequency dataset.",
)
parser.add_argument(
    "--frequency-dataset",
    type=Path,
    default=None,
    help="Select the frequency NPZ file used by --frequency-only.",
)
parser.add_argument(
    "--frequency-sweep-only",
    action="store_true",
    help="Compare the seven controlled frequency irregularity levels.",
)
parser.add_argument(
    "--frequency-output-dir",
    type=Path,
    default=Path("figures/toy/frequency"),
    help="Output directory used by --frequency-only.",
)
parser.add_argument(
    "--time-critical-only",
    action="store_true",
    help="Create only the plots for the time-critical control datasets.",
)
args = parser.parse_args()

if args.frequency_sweep_only:
    output_path = plot_frequency_irregularity_sweep()
    print(f"Saved figure to: {output_path}")
elif args.frequency_only:
    plot_kwargs = {"output_dir": args.frequency_output_dir}
    if args.frequency_dataset is not None:
        plot_kwargs["dataset_path"] = args.frequency_dataset
    for output_path in plot_frequency_datasets(**plot_kwargs):
        print(f"Saved figure to: {output_path}")
elif args.time_critical_only:
    for output_path in plot_time_critical_datasets():
        print(f"Saved figure to: {output_path}")
elif args.fixed_duration_only:
    plot_fixed_duration_datasets()
else:
    main()
