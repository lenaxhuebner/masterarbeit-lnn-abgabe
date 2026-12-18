"""Analyze temporal quality of the one-second EHUNAM window manifest."""

import argparse
import csv
from pathlib import Path

import numpy as np

from src.visualization.common import PLOT_COLORS, plt, save_figure


DEFAULT_INPUT_PATH = Path(
    "data/manifests/ehunam/loso/fold_test_f.csv"
)
DEFAULT_OUTPUT_PATH = Path("figures/ehunam/window_quality_analysis.pdf")
DEFAULT_SUMMARY_PATH = Path("figures/ehunam/window_quality_summary.csv")
DEFAULT_CONCENTRATION_OUTPUT_PATH = Path(
    "figures/ehunam/window_quality_concentration.pdf"
)
DEFAULT_CONCENTRATION_SUMMARY_PATH = Path(
    "figures/ehunam/window_quality_concentration.csv"
)
DEFAULT_LOW_FRAME_THRESHOLD = 100
SPLITS = ("train", "validation", "test")
ACTIVITIES = ("W", "S", "J", "T", "G", "F")
FRAME_THRESHOLDS = (10, 100, 250, 500)
REQUIRED_FIELDS = frozenset(
    {
        "window_id",
        "recording_group_id",
        "split",
        "set",
        "receiver",
        "subject",
        "activity",
        "window_index",
        "frame_count",
        "observed_duration_seconds",
        "median_delta_t_ms",
        "max_delta_t_ms",
    }
)
SUMMARY_FIELDS = [
    "split",
    "activity",
    "window_count",
    "frame_count_min",
    "frame_count_p01",
    "frame_count_p05",
    "frame_count_median",
    "frame_count_p95",
    "frame_count_max",
    "observed_duration_p05_seconds",
    "observed_duration_median_seconds",
    "median_delta_t_median_ms",
    "max_delta_t_median_ms",
    "max_delta_t_p95_ms",
    "max_delta_t_p99_ms",
    *[f"windows_below_{threshold}_frames" for threshold in FRAME_THRESHOLDS],
    *[f"percent_below_{threshold}_frames" for threshold in FRAME_THRESHOLDS],
]


def read_window_manifest(path: str | Path) -> list[dict[str, str]]:
    """Read the window CSV and validate the columns used by this analysis."""
    path = Path(path)
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_FIELDS.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Window manifest {path} is missing columns: "
                + ", ".join(sorted(missing))
            )
        rows = list(reader)
    if not rows:
        raise ValueError(f"Window manifest {path} is empty")
    return rows


def _values(rows: list[dict[str, str]], field: str) -> np.ndarray:
    """Convert one numeric CSV column to a NumPy array."""
    return np.asarray([float(row[field]) for row in rows], dtype=np.float64)


def quality_summary(
    rows: list[dict[str, str]], split: str, activity: str
) -> dict[str, str | int | float]:
    """Summarize one subset; ``ALL`` acts as a wildcard for either dimension."""
    selected = [
        row
        for row in rows
        if (split == "ALL" or row["split"] == split)
        and (activity == "ALL" or row["activity"] == activity)
    ]
    if not selected:
        raise ValueError(f"No windows for split={split}, activity={activity}")

    frames = _values(selected, "frame_count")
    observed = _values(selected, "observed_duration_seconds")
    median_delta = _values(selected, "median_delta_t_ms")
    max_delta = _values(selected, "max_delta_t_ms")
    result: dict[str, str | int | float] = {
        "split": split,
        "activity": activity,
        "window_count": len(selected),
        "frame_count_min": int(frames.min()),
        "frame_count_p01": float(np.quantile(frames, 0.01)),
        "frame_count_p05": float(np.quantile(frames, 0.05)),
        "frame_count_median": float(np.median(frames)),
        "frame_count_p95": float(np.quantile(frames, 0.95)),
        "frame_count_max": int(frames.max()),
        "observed_duration_p05_seconds": float(np.quantile(observed, 0.05)),
        "observed_duration_median_seconds": float(np.median(observed)),
        "median_delta_t_median_ms": float(np.median(median_delta)),
        "max_delta_t_median_ms": float(np.median(max_delta)),
        "max_delta_t_p95_ms": float(np.quantile(max_delta, 0.95)),
        "max_delta_t_p99_ms": float(np.quantile(max_delta, 0.99)),
    }
    for threshold in FRAME_THRESHOLDS:
        count = int(np.sum(frames < threshold))
        result[f"windows_below_{threshold}_frames"] = count
        result[f"percent_below_{threshold}_frames"] = 100.0 * count / frames.size
    return result


def create_summary_rows(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """Create overall, per-split and per-split/activity summary rows."""
    summaries: list[dict[str, object]] = [quality_summary(rows, "ALL", "ALL")]
    for split in SPLITS:
        if not any(row["split"] == split for row in rows):
            continue
        summaries.append(quality_summary(rows, split, "ALL"))
        for activity in ACTIVITIES:
            if any(
                row["split"] == split and row["activity"] == activity for row in rows
            ):
                summaries.append(quality_summary(rows, split, activity))
    return summaries


def concentration_summary(
    rows: list[dict[str, str]],
    group_fields: tuple[str, ...],
    threshold: int = DEFAULT_LOW_FRAME_THRESHOLD,
) -> list[dict[str, object]]:
    """Measure whether low-frame windows concentrate in metadata groups."""
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in rows:
        key = tuple(row[field] for field in group_fields)
        grouped.setdefault(key, []).append(row)

    result = []
    for key, selected in sorted(grouped.items()):
        frames = _values(selected, "frame_count")
        low_count = int(np.sum(frames < threshold))
        result.append(
            {
                "group_type": "+".join(group_fields),
                "group_value": "/".join(key),
                "window_count": len(selected),
                "low_frame_window_count": low_count,
                "low_frame_window_percent": 100.0 * low_count / len(selected),
                "median_frame_count": float(np.median(frames)),
            }
        )
    return result


def create_concentration_rows(
    rows: list[dict[str, str]], threshold: int = DEFAULT_LOW_FRAME_THRESHOLD
) -> list[dict[str, object]]:
    """Create concentration tables for receiver, recording and temporal position."""
    result = []
    for fields in (
        ("receiver",),
        ("set",),
        ("set", "receiver"),
        ("subject",),
        ("activity",),
        ("recording_group_id",),
        ("window_index",),
    ):
        result.extend(concentration_summary(rows, fields, threshold))
    return result


def plot_window_quality(
    rows: list[dict[str, str]], output_path: str | Path
) -> Path:
    """Show pooled frame counts and the fraction excluded by count thresholds."""
    frames = _values(rows, "frame_count")
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), constrained_layout=True)
    bins = np.linspace(0, max(frames.max(), 1), 70)
    axes[0].hist(frames, bins=bins, weights=np.full(frames.size, 100 / frames.size),
                 color=PLOT_COLORS[0], edgecolor="white", linewidth=.3)
    axes[0].set_title("Verteilung der Paketanzahl")
    axes[0].set_xlabel("Pakete je 1-s-Fenster")
    axes[0].set_ylabel("Anteil der Fenster in %")
    percentages = [100 * np.mean(frames < threshold) for threshold in FRAME_THRESHOLDS]
    x = np.arange(len(FRAME_THRESHOLDS))
    axes[1].bar(x, percentages, width=.55, color=PLOT_COLORS[0])
    axes[1].set_xticks(x, [str(value) for value in FRAME_THRESHOLDS])
    axes[1].set_title("Ausschluss durch Mindestpaketanzahl")
    axes[1].set_xlabel("Mindestpaketanzahl")
    axes[1].set_ylabel("Ausgeschlossene Fenster in %")
    for ax in axes:
        ax.grid(axis="y", alpha=.25)
        ax.set_axisbelow(True)
    output = save_figure(fig, Path(output_path))
    plt.close(fig)
    return output


def _concentration_map(
    rows: list[dict[str, object]], group_type: str
) -> dict[str, dict[str, object]]:
    """Index concentration rows by their displayed group value."""
    return {
        str(row["group_value"]): row
        for row in rows
        if row["group_type"] == group_type
    }


def plot_quality_concentration(
    concentration_rows: list[dict[str, object]],
    output_path: str | Path,
    threshold: int = DEFAULT_LOW_FRAME_THRESHOLD,
) -> Path:
    """Show where windows below the selected frame threshold occur."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)

    receiver_rows = _concentration_map(concentration_rows, "receiver")
    receivers = sorted(receiver_rows, key=int)
    set_receiver_rows = _concentration_map(concentration_rows, "set+receiver")
    sets = ("05", "06")
    x = np.arange(len(receivers))
    width = 0.36
    for set_index, set_name in enumerate(sets):
        values = [
            float(set_receiver_rows[f"{set_name}/{receiver}"]["low_frame_window_percent"])
            for receiver in receivers
        ]
        axes[0].bar(
            x + (set_index - 0.5) * width,
            values,
            width,
            label=f"Set {set_name}",
            color=PLOT_COLORS[set_index + 1],
        )
    axes[0].set_xticks(x, receivers)
    axes[0].set_title("Receiver getrennt nach Set")
    axes[0].set_xlabel("Receiver")
    axes[0].set_ylabel("Fenster unter Grenzwert in %")
    axes[0].legend()

    time_rows = _concentration_map(concentration_rows, "window_index")
    window_indices = sorted(time_rows, key=int)
    axes[1].plot(
        [int(value) for value in window_indices],
        [time_rows[value]["low_frame_window_percent"] for value in window_indices],
        color=PLOT_COLORS[0],
        marker="o",
        markersize=3,
        linewidth=1.2,
    )
    axes[1].set_title("Häufung über die Aufnahmezeit")
    axes[1].set_xlabel("Fensterindex (ungefähr Sekunde der Aufnahme)")
    axes[1].set_ylabel("Fenster unter Grenzwert in %")

    for axis in axes:
        axis.grid(True, axis="y", alpha=0.25)
    fig.suptitle(
        f"EHUNAM: Verteilung dünn besetzter Fenster (< {threshold} Frames)",
        fontsize=15,
    )
    output = save_figure(fig, Path(output_path))
    plt.close(fig)
    return output


def write_summary(rows: list[dict[str, object]], path: str | Path) -> Path:
    """Write reproducible numeric evidence accompanying the PDF."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_concentration_summary(
    rows: list[dict[str, object]], path: str | Path
) -> Path:
    """Write group-wise low-frame rates for reproducible follow-up checks."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "group_type",
        "group_value",
        "window_count",
        "low_frame_window_count",
        "low_frame_window_percent",
        "median_frame_count",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def create_window_quality_analysis(
    input_path: str | Path = DEFAULT_INPUT_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    summary_path: str | Path = DEFAULT_SUMMARY_PATH,
) -> tuple[Path, Path, list[dict[str, object]]]:
    """Read the manifest and create both visual and numeric analyses."""
    rows = read_window_manifest(input_path)
    summaries = create_summary_rows(rows)
    output = plot_window_quality(rows, output_path)
    summary = write_summary(summaries, summary_path)
    return output, summary, summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument(
        "--concentration-output",
        type=Path,
        default=DEFAULT_CONCENTRATION_OUTPUT_PATH,
    )
    parser.add_argument(
        "--concentration-summary",
        type=Path,
        default=DEFAULT_CONCENTRATION_SUMMARY_PATH,
    )
    parser.add_argument(
        "--low-frame-threshold", type=int, default=DEFAULT_LOW_FRAME_THRESHOLD
    )
    args = parser.parse_args()

    output, summary, summaries = create_window_quality_analysis(
        args.input, args.output, args.summary
    )
    manifest_rows = read_window_manifest(args.input)
    concentration_rows = create_concentration_rows(
        manifest_rows, args.low_frame_threshold
    )
    concentration_output = plot_quality_concentration(
        concentration_rows,
        args.concentration_output,
        args.low_frame_threshold,
    )
    concentration_summary_path = write_concentration_summary(
        concentration_rows, args.concentration_summary
    )
    overall = summaries[0]
    print(f"Saved window-quality figure to: {output}")
    print(f"Saved window-quality statistics to: {summary}")
    print(f"Saved concentration figure to: {concentration_output}")
    print(f"Saved concentration statistics to: {concentration_summary_path}")
    print(
        f"Windows: {overall['window_count']}; median frames: "
        f"{overall['frame_count_median']:.0f}; "
        f"below 100 frames: {overall['windows_below_100_frames']} "
        f"({overall['percent_below_100_frames']:.2f} %)"
    )


if __name__ == "__main__":
    main()
