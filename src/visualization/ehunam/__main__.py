"""Command-line entry point for EHUNAM visualizations."""

import argparse
from pathlib import Path

from .workflow import create_ehunam_figures


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "recording",
    type=Path,
    nargs="?",
    help="Optional path to one EHUNAM MAT file (quote paths containing #).",
)
parser.add_argument("--data-root", type=Path, default=Path("data/raw/ehunam"))
parser.add_argument("--output-dir", type=Path, default=Path("figures/ehunam"))
parser.add_argument("--output", type=Path, help="Output PDF for a single recording.")
parser.add_argument("--max-points", type=int, default=5000)
args = parser.parse_args()

# Mit Positionsargument: genau eine Datei visualisieren. Ohne Positionsargument:
# den Standardworkflow fuer Regular, Irregular und die Metadaten ausfuehren.
if args.recording is not None:
    from .overview import create_recording_overview

    output = create_recording_overview(
        args.recording, args.output, max_points=args.max_points
    )
    print(f"Saved figure to: {output}")
else:
    for path in create_ehunam_figures(args.data_root, args.output_dir):
        print(f"Saved figure to: {path}")
