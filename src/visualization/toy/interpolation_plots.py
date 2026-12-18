"""Plots comparing irregular data with regularly interpolated data."""

from pathlib import Path

import numpy as np

from src.data.toy.trajectories import get_class_name
from ..common import (
    DATASET_PATH,
    INTERPOLATED_DATASET_PATH,
    INTERPOLATION_EXAMPLE_PATH,
    PLOT_COLORS,
    limits_with_padding,
    plt,
    save_figure,
    show_y_tick_labels,
    use_ascii_tick_labels,
)


def plot_interpolation_example(
    dataset_path: Path = DATASET_PATH,
    interpolated_dataset_path: Path = INTERPOLATED_DATASET_PATH,
    output_path: Path = INTERPOLATION_EXAMPLE_PATH,
    class_id: int = 3,
    channel_idx: int = 0,
) -> None:
    """Plot the same sample before and after interpolation."""
    if not interpolated_dataset_path.exists():
        raise FileNotFoundError(
            f"Interpolated dataset not found: {interpolated_dataset_path}. "
            "Run src/data/toy/interpolate.py first."
        )

    original = np.load(dataset_path)
    interpolated = np.load(interpolated_dataset_path)

    # Eine dynamische Klasse wie running zeigt den Unterschied zwischen
    # irregular sampling und Interpolation deutlicher als standing.
    matching_indices = np.where(original["labels"] == class_id)[0]
    if len(matching_indices) == 0:
        raise ValueError(f"No sample found for class_id={class_id}")
    sample_idx = int(matching_indices[0])

    original_times = original["times"][sample_idx]
    original_signal = original["signals"][sample_idx, :, channel_idx]
    interpolated_times = interpolated["times"][sample_idx]
    interpolated_signal = interpolated["signals"][sample_idx, :, channel_idx]
    gru_assumed_regular_times = interpolated_times
    label = int(original["labels"][sample_idx])

    y_limits = limits_with_padding(
        np.concatenate([original_signal, interpolated_signal])
    )

    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)

    ax.plot(
        original_times,
        original_signal,
        marker="o",
        markersize=3.0,
        linewidth=1.1,
        label="original: echte unregelmaessige Zeitpunkte",
        color=PLOT_COLORS[0],
    )
    ax.plot(
        gru_assumed_regular_times,
        original_signal,
        marker="x",
        markersize=3.0,
        linewidth=1.0,
        linestyle=":",
        label="GRU ohne Interpolation: Werte als regulaere Sequenz",
        color=PLOT_COLORS[1],
    )
    ax.plot(
        interpolated_times,
        interpolated_signal,
        marker="o",
        markersize=2.5,
        linewidth=1.3,
        linestyle="--",
        label="linear interpoliert auf regulaeres Raster",
        color=PLOT_COLORS[3],
    )

    ax.set_title(
        "Irregulaere Daten, GRU-Annahme und Interpolation "
        f"({get_class_name(label)}, sensor_{channel_idx + 1})"
    )
    ax.set_xlabel("Zeit in s")
    ax.set_ylabel("synthetischer Signalwert")
    ax.set_ylim(y_limits)
    ax.grid(True, alpha=0.25)
    ax.legend()
    use_ascii_tick_labels(ax)
    show_y_tick_labels(ax)

    save_figure(fig, output_path)
    plt.close(fig)
