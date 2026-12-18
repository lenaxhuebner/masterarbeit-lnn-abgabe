"""Publication-ready exploratory plots for the EHUNAM CSI recordings."""

from collections import Counter
from pathlib import Path

import numpy as np

from src.data.ehunam.loading import (
    EHUNAMMetadata,
    EHUNAMRecording,
    active_subcarrier_indices,
)
from src.visualization.common import PLOT_COLORS, plt, save_figure, use_ascii_tick_labels


def _indices_for_plot(length: int, max_points: int) -> np.ndarray:
    """Select at most ``max_points`` evenly across a complete recording."""
    if length <= max_points:
        return np.arange(length)
    return np.linspace(0, length - 1, max_points, dtype=np.int64)


def plot_csi_recording(
    recording: EHUNAMRecording,
    output_path: Path,
    *,
    max_points: int = 3000,
    max_subcarriers: int = 4,
) -> Path:
    """Plot CSI amplitude, phase and RSSI for one representative recording."""
    valid_timestamps = recording.valid_timestamps
    valid_csi = recording.valid_csi
    valid_rssi = recording.valid_rssi
    indices = _indices_for_plot(valid_timestamps.size, max_points)
    times = valid_timestamps[indices]
    times = times - times[0]
    # Some edge/DC carriers are constant or unused. Select evenly across the
    # carriers that actually vary so those technical placeholders do not
    # dominate the common amplitude scale.
    active_carriers = active_subcarrier_indices(
        valid_csi.shape[1],
        recording.metadata.bandwidth_mhz,
        recording.metadata.environment_name,
    )
    carrier_variation = np.std(
        np.abs(valid_csi[np.ix_(indices, active_carriers)]), axis=0
    )
    valid_carriers = active_carriers[carrier_variation > 1e-9]
    if valid_carriers.size == 0:
        valid_carriers = active_carriers
    carrier_indices = valid_carriers[
        np.linspace(
            0,
            valid_carriers.size - 1,
            min(max_subcarriers, valid_carriers.size),
            dtype=np.int64,
        )
    ]
    csi = valid_csi[np.ix_(indices, carrier_indices)]

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    for column, carrier in enumerate(carrier_indices):
        color = PLOT_COLORS[column % len(PLOT_COLORS)]
        label = f"Subträger {carrier + 1}"
        axes[0].plot(times, 20 * np.log10(np.maximum(np.abs(csi[:, column]), 1e-12)),
                     color=color, linewidth=0.8, label=label)
        axes[1].plot(times, np.unwrap(np.angle(csi[:, column])), color=color,
                     linewidth=0.8, label=label)

    axes[2].scatter(
        times,
        valid_rssi[indices],
        color=PLOT_COLORS[0],
        s=14,
        alpha=0.85,
        edgecolors="none",
    )
    axes[0].set_ylabel("Amplitude in dB")
    axes[1].set_ylabel("Phase in rad")
    axes[2].set_ylabel("RSSI in dBm")
    axes[2].set_xlabel("Zeit in s")
    axes[0].legend(ncol=2, fontsize=8)
    metadata = recording.metadata
    fig.suptitle(
        f"EHUNAM-CSI: {metadata.sampling}, Person {metadata.subject}, "
        f"Aktivität {metadata.activity}"
    )
    for ax in axes:
        ax.grid(True, alpha=0.25)
        use_ascii_tick_labels(ax)
    result = save_figure(fig, output_path)
    plt.close(fig)
    return result


def plot_sampling_comparison(
    recordings: dict[str, EHUNAMRecording], output_path: Path
) -> Path:
    """Compare positive inter-packet intervals across acquisition variants."""
    fig, axes = plt.subplots(1, len(recordings), figsize=(11, 4), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for index, (name, recording) in enumerate(recordings.items()):
        # TimeStamp enthaelt absolute/fortlaufende Sekunden; erst np.diff macht
        # daraus die fuer das Modell relevanten Zeitabstaende.
        deltas = np.diff(recording.valid_timestamps)
        deltas = deltas[np.isfinite(deltas) & (deltas > 0)] * 1000.0
        upper = float(np.quantile(deltas, 0.995))
        axes[index].hist(deltas, bins=60, range=(0, upper), color=PLOT_COLORS[index],
                         edgecolor="white")
        axes[index].set_title(name.capitalize())
        axes[index].set_xlabel("Zeitabstand in ms")
        axes[index].set_ylabel("Anzahl")
        axes[index].grid(True, axis="y", alpha=0.25)
        use_ascii_tick_labels(axes[index])
    fig.suptitle("EHUNAM: Verteilung der Zeitabstände")
    result = save_figure(fig, output_path)
    plt.close(fig)
    return result


def plot_metadata_distribution(metadata: list[EHUNAMMetadata], output_path: Path) -> Path:
    """Summarize recording counts by activity and acquisition variant."""
    activities = sorted({item.activity for item in metadata})
    samplings = sorted({item.sampling for item in metadata})
    # Da die Informationen aus den Dateinamen stammen, benoetigt dieser Plot
    # keinen RAM-intensiven Scan der CSI-Matrizen.
    counts = Counter((item.sampling, item.activity) for item in metadata)
    x = np.arange(len(activities))
    width = 0.8 / max(len(samplings), 1)
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for index, sampling in enumerate(samplings):
        values = [counts[sampling, activity] for activity in activities]
        ax.bar(x + (index - (len(samplings) - 1) / 2) * width, values, width,
               label=sampling.capitalize(), color=PLOT_COLORS[index])
    # Hier bewusst nicht use_ascii_tick_labels auf der x-Achse verwenden: Der
    # numerische Formatter wuerde die kategorialen Aktivitaetscodes ersetzen.
    ax.set_xticks(x, activities)
    ax.set_xlabel("Aktivitätscode")
    ax.set_ylabel("Anzahl Aufnahmen")
    ax.set_title("EHUNAM: Verteilung der Aufnahmen nach Aktivität")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.25)
    result = save_figure(fig, output_path)
    plt.close(fig)
    return result
