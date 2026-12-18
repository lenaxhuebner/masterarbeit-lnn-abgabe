"""Two-panel overview of one EHUNAM CSI recording."""

from pathlib import Path

import numpy as np

from src.data.ehunam.loading import (
    EHUNAMRecording,
    active_subcarrier_indices,
    load_recording,
)
from src.visualization.common import PLOT_COLORS, plt, save_figure, use_ascii_tick_labels


def _varying_subcarriers(
    csi: np.ndarray,
    count: int,
    candidate_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Spread the selection over active carriers that vary in this recording."""
    if candidate_indices is None:
        candidate_indices = np.arange(csi.shape[1])
    variation = np.std(np.abs(csi[:, candidate_indices]), axis=0)
    valid = candidate_indices[variation > 1e-9]
    if valid.size == 0:
        valid = candidate_indices
    return valid[np.linspace(0, valid.size - 1, min(count, valid.size), dtype=int)]


def plot_recording_overview(
    recording: EHUNAMRecording,
    output_path: str | Path,
    *,
    max_points: int = 5000,
    subcarrier_count: int = 4,
) -> Path:
    """Plot CSI amplitude and the delta-time course of one recording."""
    # Dieselbe Gueltigkeitsmaske liegt der Zeitachse und den CSI-Frames
    # zugrunde, damit beide nach der Bereinigung synchron bleiben.
    timestamps = recording.valid_timestamps
    csi = recording.valid_csi
    if timestamps.size < 2:
        raise ValueError("At least two valid EHUNAM timestamps are required")
    # Jede Aufnahme bekommt fuer die Darstellung eine relative Zeitachse ab 0 s.
    times = timestamps - timestamps[0]
    # Alle Zeitplots verwenden alle gueltigen Frames. Bei grossen Aufnahmen
    # werden ihre Datenlayer innerhalb der PDF rasterisiert, damit keine
    # Dynamik durch Subsampling verloren geht.
    dense_recording = times.size > max_points
    csi_indices = np.arange(times.size)
    active_carriers = active_subcarrier_indices(
        csi.shape[1],
        recording.metadata.bandwidth_mhz,
        recording.metadata.environment_name,
    )
    carriers = _varying_subcarriers(
        csi, subcarrier_count, active_carriers
    )
    deltas_ms = np.diff(timestamps) * 1000.0

    fig, axes = plt.subplots(
        2, 1, figsize=(14, 8), sharex=True, constrained_layout=True
    )
    for index, carrier in enumerate(carriers):
        axes[0].plot(
            times[csi_indices],
            np.abs(csi[:, carrier]),
            linewidth=0.55,
            color=PLOT_COLORS[index],
            label=f"Subträger {carrier + 1}",
            rasterized=dense_recording,
        )
    axes[0].set_title("CSI-Amplitude")
    axes[0].set_ylabel("|CSI|")
    axes[0].legend(fontsize=8, ncol=2)

    # Jeder vertikale Strich beginnt bei der natuerlichen delta_t-Basis 0 ms
    # und endet am gemessenen Frameabstand. Anders als eine Verbindungslinie
    # behauptet er keine Zwischenwerte zwischen benachbarten Messpunkten.
    delta_times = times[1:]
    plotted_deltas = deltas_ms
    # Bei zehntausenden Frames wuerden die Stem-Linien zu einer geschlossenen
    # Flaeche verschmelzen. Die rasterisierte Punktwolke zeigt dort alle Werte.
    if not dense_recording:
        axes[1].vlines(
            delta_times,
            0.0,
            plotted_deltas,
            linewidth=0.45,
            alpha=0.3,
            color=PLOT_COLORS[0],
        )
    axes[1].scatter(
        delta_times,
        plotted_deltas,
        s=1.0 if dense_recording else 10.0,
        alpha=0.35 if dense_recording else 0.85,
        color=PLOT_COLORS[0],
        edgecolors="none",
        rasterized=dense_recording,
    )
    if dense_recording:
        # Alle Werte bleiben als Dichtehintergrund sichtbar. Die groessten
        # 0,5 % werden zusaetzlich hervorgehoben, damit seltene Paketluecken in
        # der Punktwolke nicht optisch verschwinden.
        outlier_threshold = float(np.quantile(plotted_deltas, 0.995))
        outliers = plotted_deltas >= outlier_threshold
        axes[1].vlines(
            delta_times[outliers],
            0.0,
            plotted_deltas[outliers],
            linewidth=0.5,
            alpha=0.35,
            color=PLOT_COLORS[0],
            rasterized=True,
        )
        axes[1].scatter(
            delta_times[outliers],
            plotted_deltas[outliers],
            s=9,
            alpha=0.9,
            color=PLOT_COLORS[0],
            edgecolors="none",
            label="größte 0,5 %",
            rasterized=True,
        )
        axes[1].legend(fontsize=8)
    axes[1].set_title("Zeitabstände zwischen CSI-Frames")
    axes[1].set_ylabel("Δt in ms")
    axes[1].set_ylim(bottom=0.0)
    axes[1].set_xlabel("Zeit in s")

    for ax in axes:
        ax.grid(True, alpha=0.25)
        use_ascii_tick_labels(ax)

    metadata = recording.metadata
    details = [
        f"Aktivität: {metadata.activity}",
        f"Frames: {timestamps.size:,}",
        f"ungültige Zeitstempel: {recording.invalid_timestamp_indices.size}",
    ]
    if metadata.bandwidth_mhz is not None:
        details.insert(1, f"Bandbreite: {metadata.bandwidth_mhz:g} MHz")
    fig.suptitle(f"{metadata.path.name}\n" + " | ".join(details), fontsize=14)
    # save_figure vereinheitlicht Verzeichnisanlage und PDF-Einstellungen fuer
    # Toy- und EHUNAM-Abbildungen.
    result = save_figure(fig, Path(output_path))
    plt.close(fig)
    return result


def create_recording_overview(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    max_points: int = 5000,
) -> Path:
    """Load and visualize one recording without modifying its raw MAT file."""
    input_path = Path(input_path)
    # Ohne explizites Ziel entsteht ein reproduzierbarer Name unter figures/.
    if output_path is None:
        output_path = Path("figures/ehunam") / f"{input_path.stem}_overview.pdf"
    return plot_recording_overview(
        load_recording(input_path), output_path, max_points=max_points
    )
