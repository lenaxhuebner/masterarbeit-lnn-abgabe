"""Create a lightweight CSV index of the local EHUNAM HAR recordings."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .loading import (
    active_subcarrier_indices,
    parse_recording_path,
    timestamp_validity_mask,
)


DEFAULT_DATA_ROOT = Path("data/raw/ehunam")
DEFAULT_OUTPUT_PATH = Path("data/manifests/ehunam/har_recordings.csv")
DEFAULT_TRAINING_CANDIDATES_OUTPUT_PATH = Path(
    "data/manifests/ehunam/har_irregular_single_label_sets_05_06.csv"
)
SINGLE_LABEL_ACTIVITIES = frozenset({"W", "S", "J", "T", "G", "F"})
TRAINING_SETS = frozenset({"05", "06"})


MANIFEST_FIELDS = [
    "relative_path",
    "recording_group_id",
    "sampling",
    "set",
    "receiver",
    "subject",
    "activity",
    "is_multilabel",
    "bandwidth_mhz",
    "subcarrier_count",
    "active_subcarrier_count",
    "frame_count",
    "valid_frame_count",
    "invalid_timestamp_count",
    "duration_seconds",
    "median_delta_t_ms",
    "mean_delta_t_ms",
    "p95_delta_t_ms",
    "p99_delta_t_ms",
    "max_delta_t_ms",
]


def recording_group_id(path: str | Path) -> str:
    """Return an ID shared by simultaneous files from different receivers."""
    path = Path(path)
    parts = path.stem.split("_")
    if len(parts) < 9 or parts[3] != "HAR":
        raise ValueError(f"Not a supported EHUNAM HAR filename: {path.name}")
    # Feld 3 ist die Receiver-ID. Alle anderen Felder beschreiben die
    # gemeinsame physische Aufnahme und bleiben Bestandteil der Gruppen-ID.
    without_receiver = parts[:2] + parts[3:]
    return f"{path.parent.name}/{'_'.join(without_receiver)}"


def _scalar(data: dict, key: str, default=None):
    value = data.get(key)
    if value is None or np.asarray(value).size == 0:
        return default
    return np.asarray(value).reshape(-1)[0].item()


def inspect_recording(path: str | Path, data_root: str | Path) -> dict:
    """Inspect one MAT file without loading its large CSI matrix."""
    path = Path(path)
    data_root = Path(data_root)
    metadata = parse_recording_path(path)
    fields = [
        "TimeStamp",
        "Activity",
        "People",
        "Rx",
        "BW",
        "Subcarriers",
    ]
    data = loadmat(path, variable_names=fields, simplify_cells=True)
    if "TimeStamp" not in data:
        raise ValueError(f"Missing EHUNAM field TimeStamp in {path}")

    timestamps = np.asarray(data["TimeStamp"], dtype=np.float64).reshape(-1)
    valid_mask = timestamp_validity_mask(timestamps)
    valid_timestamps = timestamps[valid_mask]
    delta_times_ms = np.diff(valid_timestamps) * 1000.0

    activity = str(_scalar(data, "Activity", metadata.activity))
    subject = str(_scalar(data, "People", metadata.subject))
    receiver = int(_scalar(data, "Rx", metadata.receiver_from_filename))
    bandwidth = float(_scalar(data, "BW", np.nan))
    subcarrier_count = int(_scalar(data, "Subcarriers", 0))
    try:
        active_count = int(
            active_subcarrier_indices(subcarrier_count, bandwidth).size
        )
    except ValueError:
        active_count = 0

    def delta_stat(function) -> float:
        return float(function(delta_times_ms)) if delta_times_ms.size else np.nan

    duration = (
        float(valid_timestamps[-1] - valid_timestamps[0])
        if valid_timestamps.size >= 2
        else np.nan
    )
    return {
        "relative_path": path.relative_to(data_root).as_posix(),
        "recording_group_id": recording_group_id(path),
        "sampling": metadata.sampling,
        "set": metadata.environment,
        "receiver": receiver,
        "subject": subject,
        "activity": activity,
        "is_multilabel": len(activity) > 1,
        "bandwidth_mhz": bandwidth,
        "subcarrier_count": subcarrier_count,
        "active_subcarrier_count": active_count,
        "frame_count": int(timestamps.size),
        "valid_frame_count": int(valid_mask.sum()),
        "invalid_timestamp_count": int((~valid_mask).sum()),
        "duration_seconds": duration,
        "median_delta_t_ms": delta_stat(np.median),
        "mean_delta_t_ms": delta_stat(np.mean),
        "p95_delta_t_ms": delta_stat(lambda values: np.quantile(values, 0.95)),
        "p99_delta_t_ms": delta_stat(lambda values: np.quantile(values, 0.99)),
        "max_delta_t_ms": delta_stat(np.max),
    }


def write_manifest(rows: list[dict], output_path: str | Path) -> Path:
    """Write manifest rows with a stable column order."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def select_training_candidates(rows: list[dict]) -> list[dict]:
    """Keep balanced irregular six-class recordings from sets 05 and 06."""
    return [
        row
        for row in rows
        if row["sampling"] == "irregular"
        and row["set"] in TRAINING_SETS
        and not row["is_multilabel"]
        and row["activity"] in SINGLE_LABEL_ACTIVITIES
    ]


def create_manifest(
    data_root: str | Path = DEFAULT_DATA_ROOT,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
) -> list[dict]:
    """Inspect all local EHUNAM HAR files and write a deterministic CSV."""
    data_root = Path(data_root)
    paths = sorted(data_root.glob("*/*.mat"))
    if not paths:
        raise FileNotFoundError(f"No EHUNAM MAT files found below {data_root}")

    rows = [inspect_recording(path, data_root) for path in paths]
    write_manifest(rows, output_path)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--training-candidates-output",
        type=Path,
        default=DEFAULT_TRAINING_CANDIDATES_OUTPUT_PATH,
    )
    args = parser.parse_args()

    rows = create_manifest(args.data_root, args.output)
    training_candidates = select_training_candidates(rows)
    write_manifest(training_candidates, args.training_candidates_output)
    print(f"Saved {len(rows)} EHUNAM recordings to: {args.output}")
    print(
        f"Saved {len(training_candidates)} set-05/06 training candidates to: "
        f"{args.training_candidates_output}"
    )


if __name__ == "__main__":
    main()
