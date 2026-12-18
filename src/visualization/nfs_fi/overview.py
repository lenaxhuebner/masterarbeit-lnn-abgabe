"""Publication-ready overview plots for individual NFS-Fi samples."""

from pathlib import Path

import numpy as np
from scipy.io import loadmat

from src.visualization.common import PLOT_COLORS, plt, save_figure


ACTIVITY_NAMES = {
    0: "Push & Pull",
    1: "Sweeping",
    2: "Drawing Circle",
    3: "Zig & Zag",
    4: "Phone Typing",
    5: "Handshaking",
    6: "Bending",
    7: "Jumping",
    8: "Rotating",
    9: "Walking",
}

SCENARIO_NAMES = {
    0: "Meeting Room",
    1: "Lecture Room",
    2: "Discussion Room",
    3: "Classroom",
    4: "Office Room",
    5: "Self-study Room",
}


def domain_file(data_root: Path, domain: int) -> Path:
    """Resolve one of the three published NFS-Fi domain archives."""
    if not 0 <= domain <= 55:
        raise ValueError("domain must be between 0 and 55")
    if domain <= 15:
        group = "Raw_Data0-15"
    elif domain <= 35:
        group = "Raw_Data16-35"
    else:
        group = "Raw_Data36-55"
    path = data_root / group / f"Data_Domain{domain}.mat"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def _load_sample(path: Path, sample_index: int) -> tuple[object, int, int, int]:
    content = loadmat(
        path,
        squeeze_me=True,
        struct_as_record=False,
        variable_names=["Data", "Domain", "Label", "Scena"],
    )
    samples = np.atleast_1d(content["Data"])
    if not 0 <= sample_index < samples.size:
        raise IndexError(
            f"sample_index {sample_index} outside [0, {samples.size - 1}]"
        )
    return (
        samples.flat[sample_index],
        int(np.atleast_1d(content["Domain"]).flat[sample_index]),
        int(np.atleast_1d(content["Label"]).flat[sample_index]),
        int(np.atleast_1d(content["Scena"]).flat[sample_index]),
    )


def create_sample_overview(
    path: str | Path,
    sample_index: int,
    output_path: str | Path,
    *,
    trace_count: int = 4,
) -> Path:
    """Plot CSI amplitude, representative traces, RSSI and packet intervals."""
    path = Path(path)
    sample, domain, label, scenario = _load_sample(path, sample_index)
    csi = np.asarray(sample.csi)
    rssi = np.asarray(sample.rssi)
    times = np.asarray(sample.time, dtype=np.float64).reshape(-1)
    if csi.ndim != 2 or csi.shape[0] != times.size:
        raise ValueError("CSI must have shape (packets, features)")
    if rssi.ndim == 1:
        rssi = rssi[:, None]
    if rssi.shape[0] != times.size:
        raise ValueError("RSSI and time axes have inconsistent lengths")

    relative_times = times - times[0]
    amplitude_db = 20.0 * np.log10(np.maximum(np.abs(csi), 1e-12))
    centered_db = amplitude_db - np.median(amplitude_db, axis=0, keepdims=True)
    feature_variation = np.std(centered_db, axis=0)
    selected = np.argsort(feature_variation)[-min(trace_count, csi.shape[1]) :]
    selected = selected[np.argsort(selected)]
    delta_ms = np.diff(times) * 1000.0

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 8), constrained_layout=True
    )
    heatmap = axes[0, 0].pcolormesh(
        relative_times,
        np.arange(csi.shape[1]),
        centered_db.T,
        shading="auto",
        cmap="RdBu_r",
        vmin=-8,
        vmax=8,
        rasterized=True,
    )
    fig.colorbar(heatmap, ax=axes[0, 0], label="Abweichung in dB")
    axes[0, 0].set_title("CSI-Amplitude relativ zum Kanalmedian")
    axes[0, 0].set_xlabel("Zeit in s")
    axes[0, 0].set_ylabel("CSI-Feature")

    for index, feature in enumerate(selected):
        axes[0, 1].plot(
            relative_times,
            centered_db[:, feature],
            color=PLOT_COLORS[index % len(PLOT_COLORS)],
            linewidth=1.0,
            label=f"Feature {feature}",
        )
    axes[0, 1].set_title("CSI-Features mit hoher zeitlicher Variation")
    axes[0, 1].set_xlabel("Zeit in s")
    axes[0, 1].set_ylabel("Zentrierte Amplitude in dB")
    axes[0, 1].legend(fontsize=8)

    for antenna in range(rssi.shape[1]):
        axes[1, 0].plot(
            relative_times,
            rssi[:, antenna],
            marker="o",
            markersize=2.5,
            linewidth=0.8,
            color=PLOT_COLORS[antenna % len(PLOT_COLORS)],
            label=f"Antenne {antenna + 1}",
        )
    axes[1, 0].set_title("RSSI")
    axes[1, 0].set_xlabel("Zeit in s")
    axes[1, 0].set_ylabel("RSSI in dBm")
    axes[1, 0].legend(fontsize=8)

    axes[1, 1].scatter(
        relative_times[1:],
        delta_ms,
        s=18,
        color=PLOT_COLORS[0],
        edgecolors="none",
    )
    median_delta = float(np.median(delta_ms))
    axes[1, 1].axhline(
        median_delta,
        color=PLOT_COLORS[3],
        linestyle="--",
        linewidth=1.0,
        label=f"Median: {median_delta:.1f} ms",
    )
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_title("Unregelmäßige Paketabstände")
    axes[1, 1].set_xlabel("Zeit in s")
    axes[1, 1].set_ylabel("Zeit seit vorherigem Paket in ms")
    axes[1, 1].legend(fontsize=8)

    for ax in axes.flat:
        ax.grid(True, alpha=0.2)
    activity = ACTIVITY_NAMES.get(label, str(label))
    scene = SCENARIO_NAMES.get(scenario, str(scenario))
    fig.suptitle(
        f"NFS-Fi: {activity} | Person {domain} | {scene} | "
        f"{times.size} Pakete in {relative_times[-1]:.2f} s"
    )
    result = save_figure(fig, Path(output_path))
    plt.close(fig)
    return result

