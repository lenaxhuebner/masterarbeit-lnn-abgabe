"""Compare EHUNAM CSI windows of different durations."""

import argparse
import csv
import gc
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from src.data.ehunam.loading import active_subcarrier_indices, load_recording
from src.data.ehunam.splitting import read_manifest
from src.visualization.common import plt, save_figure


DEFAULT_MANIFEST_PATH = Path(
    "data/manifests/ehunam/loso/fold_test_f.csv"
)
DEFAULT_DATA_ROOT = Path("data/raw/ehunam")
DEFAULT_OUTPUT_PATH = Path("figures/ehunam/window_length_analysis.pdf")
DEFAULT_METRICS_PATH = Path("figures/ehunam/window_length_analysis.csv")
DEFAULT_DURATIONS = (0.5, 1.0, 2.0, 3.0, 5.0)
ACTIVITY_ORDER = ("W", "S", "J", "T", "G", "F")
DEFAULT_DISPLAY_ACTIVITIES = ("S", "W", "F")


def select_recordings(
    rows: list[dict[str, str]],
    split: str,
    receiver: int,
    activities: tuple[str, ...] = ACTIVITY_ORDER,
) -> list[dict[str, str]]:
    """Select one deterministic receiver recording for every activity."""
    selected = []
    for activity in activities:
        candidates = sorted(
            (
                row
                for row in rows
                if row.get("split") == split
                and row["activity"] == activity
                and int(row["receiver"]) == receiver
            ),
            key=lambda row: row["relative_path"],
        )
        if not candidates:
            raise ValueError(
                f"No {split} recording for activity {activity} and receiver {receiver}"
            )
        selected.append(candidates[0])
    return selected


def centered_window_mask(
    times: np.ndarray, duration_seconds: float, center_seconds: float
) -> np.ndarray:
    """Select a duration in physical time rather than a fixed frame count."""
    if duration_seconds <= 0:
        raise ValueError("Window durations must be positive")
    half_duration = duration_seconds / 2.0
    return (times >= center_seconds - half_duration) & (
        times <= center_seconds + half_duration
    )


def aggregate_for_display(
    times: np.ndarray, values: np.ndarray, max_columns: int
) -> tuple[np.ndarray, np.ndarray]:
    """Average all frames into time pixels without randomly dropping frames."""
    if times.ndim != 1 or values.ndim != 2 or values.shape[0] != times.size:
        raise ValueError("times and values must have aligned frame dimensions")
    if times.size == 0:
        raise ValueError("Cannot aggregate an empty time window")
    if max_columns < 1:
        raise ValueError("max_columns must be positive")

    column_count = min(max_columns, times.size)
    if column_count == times.size:
        return times.copy(), values.T.copy()

    # Die Grenzen liegen in realer Zeit. Jeder Frame wird genau einem Pixel
    # zugeordnet; anders als beim Subsampling geht dadurch kein Frame verloren.
    edges = np.linspace(times[0], times[-1], column_count + 1)
    starts = np.searchsorted(times, edges[:-1], side="left")
    stops = np.searchsorted(times, edges[1:], side="left")
    stops[-1] = times.size
    image = np.full((values.shape[1], column_count), np.nan, dtype=np.float64)
    centers = (edges[:-1] + edges[1:]) / 2.0
    for column, (start, stop) in enumerate(zip(starts, stops)):
        if stop > start:
            image[:, column] = values[start:stop].mean(axis=0)
    return centers, image


def _normalization_statistics(amplitudes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute robust per-subcarrier reference values for comparable windows."""
    centers = np.median(amplitudes, axis=0)
    scales = np.std(amplitudes, axis=0)
    scales[scales < 1e-12] = 1.0
    return centers, scales


def _relative_variation_percent(amplitudes: np.ndarray) -> float:
    """Summarize CSI variation while reducing sensitivity to absolute gain."""
    means = np.mean(amplitudes, axis=0)
    standard_deviations = np.std(amplitudes, axis=0)
    usable = np.abs(means) > 1e-12
    if not np.any(usable):
        return 0.0
    return float(np.median(standard_deviations[usable] / np.abs(means[usable])) * 100)


def create_window_analysis(
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
    *,
    durations: tuple[float, ...] = DEFAULT_DURATIONS,
    split: str = "train",
    receiver: int = 1,
    max_columns: int = 400,
    display_activities: tuple[str, ...] = DEFAULT_DISPLAY_ACTIVITIES,
) -> tuple[Path, Path]:
    """Plot representative activities and save statistics for all activities."""
    rows, _ = read_manifest(manifest_path)
    recordings = select_recordings(rows, split, receiver)
    durations = tuple(sorted(durations))
    if not durations:
        raise ValueError("At least one window duration is required")
    display_activities = tuple(dict.fromkeys(display_activities))
    if not display_activities:
        raise ValueError("At least one display activity is required")
    unknown_activities = set(display_activities).difference(ACTIVITY_ORDER)
    if unknown_activities:
        raise ValueError(
            "Unknown display activities: " + ", ".join(sorted(unknown_activities))
        )
    display_row_indices = {
        activity: index for index, activity in enumerate(display_activities)
    }

    fig, axes = plt.subplots(
        len(display_activities),
        len(durations),
        # Die Hoehe richtet sich nur nach den tatsaechlich dargestellten drei
        # Aktivitaeten. So werden die Heatmaps nicht unnoetig vertikal gestreckt.
        figsize=(3.5 * len(durations), 2.3 * len(display_activities)),
        squeeze=False,
        constrained_layout=True,
    )
    color_map = LinearSegmentedColormap.from_list(
        "kit_blue_grey_red", ["#4664AA", "#F7F7F7", "#A22223"], N=257
    )
    color_norm = TwoSlopeNorm(vmin=-3.0, vcenter=0.0, vmax=3.0)
    metric_rows = []
    last_image = None

    for row in recordings:
        path = Path(data_root) / row["relative_path"]
        recording = load_recording(path)
        times = recording.relative_times
        active = active_subcarrier_indices(
            recording.valid_csi.shape[1],
            recording.metadata.bandwidth_mhz,
            recording.metadata.environment_name,
        )
        amplitudes = np.abs(recording.valid_csi[:, active])
        center = float((times[0] + times[-1]) / 2.0)

        is_displayed = row["activity"] in display_row_indices
        if is_displayed:
            # Alle Spalten derselben Zeile verwenden die Statistik des groessten
            # Fensters. Dadurch erzeugt ein kurzes Fenster nicht kuenstlich mehr
            # Kontrast und die Fensterlaengen bleiben visuell vergleichbar.
            reference_mask = centered_window_mask(times, max(durations), center)
            normalization_center, normalization_scale = _normalization_statistics(
                amplitudes[reference_mask]
            )

        for column_index, duration in enumerate(durations):
            mask = centered_window_mask(times, duration, center)
            window_times = times[mask]
            window_amplitudes = amplitudes[mask]
            if window_times.size < 2:
                raise ValueError(
                    f"Window {duration:g} s in {path.name} contains fewer than two frames"
                )

            actual_duration = float(window_times[-1] - window_times[0])
            variation = _relative_variation_percent(window_amplitudes)
            if is_displayed:
                normalized = (
                    window_amplitudes - normalization_center
                ) / normalization_scale
                normalized = np.clip(normalized, -3.0, 3.0)
                display_times, image = aggregate_for_display(
                    window_times - center, normalized, max_columns
                )
                row_index = display_row_indices[row["activity"]]
                axis = axes[row_index, column_index]
                last_image = axis.imshow(
                    image,
                    aspect="auto",
                    origin="lower",
                    interpolation="nearest",
                    extent=(display_times[0], display_times[-1], 1, active.size),
                    cmap=color_map,
                    norm=color_norm,
                    rasterized=True,
                )
                axis.set_title(
                    f"{duration:g} s | {window_times.size:,} Frames\n"
                    f"rel. Variation: {variation:.1f} %",
                    fontsize=9,
                )
                if column_index == 0:
                    axis.set_ylabel(
                        f"Aktivität {row['activity']}\naktiver Subträger",
                        fontsize=9,
                    )
                if row_index == len(display_activities) - 1:
                    axis.set_xlabel("Zeit relativ zur Fenstermitte in s")
            metric_rows.append(
                {
                    "activity": row["activity"],
                    "subject": row["subject"],
                    "receiver": row["receiver"],
                    "recording_group_id": row["recording_group_id"],
                    "requested_duration_seconds": duration,
                    "actual_duration_seconds": actual_duration,
                    "frame_count": int(window_times.size),
                    "median_relative_csi_variation_percent": variation,
                }
            )

        # Die grosse Rohaufnahme wird nicht laenger gehalten als fuer ihre
        # Aktivitaetszeile notwendig.
        del recording, amplitudes
        gc.collect()

    fig.suptitle(
        "EHUNAM: CSI-Struktur bei verschiedenen zeitlichen Fensterlängen\n"
        f"Split {split}, Receiver {receiver}; Fenster jeweils um die Aufnahmemitte",
        fontsize=14,
    )
    if last_image is not None:
        thesis_layout = Path(output_path).name == "window_length_analysis.pdf"
        fig.colorbar(
            last_image,
            ax=axes,
            label=("Standardisierte CSI-Amplitude" if thesis_layout
                   else "standardisierte CSI-Amplitude (begrenzt auf ±3)"),
            orientation="horizontal" if thesis_layout else "vertical",
            shrink=0.65,
        )
    output = save_figure(fig, Path(output_path))
    plt.close(fig)

    metrics = Path(metrics_path)
    metrics.parent.mkdir(parents=True, exist_ok=True)
    with metrics.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)
    return output, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument(
        "--durations",
        nargs="+",
        type=float,
        default=list(DEFAULT_DURATIONS),
        metavar="SECONDS",
    )
    parser.add_argument("--split", choices=("train", "validation", "test"), default="train")
    parser.add_argument("--receiver", type=int, default=1)
    parser.add_argument("--max-columns", type=int, default=400)
    parser.add_argument(
        "--display-activities",
        nargs="+",
        choices=ACTIVITY_ORDER,
        default=list(DEFAULT_DISPLAY_ACTIVITIES),
    )
    args = parser.parse_args()

    output, metrics = create_window_analysis(
        args.manifest,
        args.data_root,
        args.output,
        args.metrics,
        durations=tuple(args.durations),
        split=args.split,
        receiver=args.receiver,
        max_columns=args.max_columns,
        display_activities=tuple(args.display_activities),
    )
    print(f"Saved window comparison to: {output}")
    print(f"Saved window statistics to: {metrics}")


if __name__ == "__main__":
    main()
