"""Create an overview of one raw NFS-Fi activity sample."""

import argparse
from pathlib import Path

from .overview import create_sample_overview, domain_file


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--domain", type=int, default=37, choices=range(56))
parser.add_argument("--sample-index", type=int, default=0)
parser.add_argument("--data-root", type=Path, default=Path("data/raw/nfs_fi"))
parser.add_argument("--output", type=Path)
args = parser.parse_args()

source = domain_file(args.data_root, args.domain)
output = args.output or Path("figures/nfs_fi") / (
    f"domain{args.domain}_sample{args.sample_index}_overview.pdf"
)
result = create_sample_overview(source, args.sample_index, output)
print(f"Saved figure to: {result}")

