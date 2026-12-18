"""Shared CSV output for dataset manifests."""

import csv
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path


def write_manifest_rows(
    path: str | Path,
    rows: Iterable[Mapping[str, object]],
    *,
    fieldnames: Sequence[str],
) -> None:
    """Write UTF-8 CSV and replace the target after successful serialization."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
