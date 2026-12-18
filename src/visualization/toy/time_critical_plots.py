"""Visualizations for the time-critical control datasets."""

from pathlib import Path

import numpy as np

from ..common import (
    PLOT_COLORS,
    limits_with_padding,
    plt,
    save_figure,
    show_y_tick_labels,
    use_ascii_tick_labels,
)


TIME_CRITICAL_DATA_DIR = Path("data/generated/time_critical")
TIME_CRITICAL_FIGURE_DIR = Path("figures/toy/time_critical")
STRICT_DATASET_PATH = TIME_CRITICAL_DATA_DIR / "toy_dataset_time_critical.npz"
WEAK_CUES_DATASET_PATH = (
    TIME_CRITICAL_DATA_DIR
    / "toy_dataset_time_critical_weak_signal_cues.npz"
)

CLASS_LABELS = (
    "sehr schnell",
    "schnell",
    "eher schnell",
    "eher langsam",
    "langsam",
    "sehr langsam",
)


def _load_dataset(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    required_keys = {
        "times",
        "delta_times",
        "signals",
        "labels",
        "signal_group_ids",
    }
    with np.load(path) as loaded:
        missing = required_keys.difference(loaded.files)
        if missing:
            raise ValueError(f"Dataset is missing keys: {sorted(missing)}")
        return {key: loaded[key] for key in loaded.files}


def _select_complete_group(dataset: dict[str, np.ndarray]) -> np.ndarray:
    """Return class-ordered indices of one complete paired signal group."""
    labels = dataset["labels"]
    group_ids = dataset["signal_group_ids"]
    class_ids = np.unique(labels)

    for group_id in np.unique(group_ids):
        indices = np.flatnonzero(group_ids == group_id)
        if np.array_equal(np.sort(labels[indices]), class_ids):
            return indices[np.argsort(labels[indices])]
    raise ValueError("Dataset does not contain a complete signal group")


def plot_time_critical_dataset(
    dataset_path: Path,
    output_path: Path,
    title: str,
    channel_idx: int = 0,
) -> Path:
    """Compare one paired signal group by index and physical time."""
    dataset = _load_dataset(dataset_path)
    selected = _select_complete_group(dataset)
    class_ids = dataset["labels"][selected]
    signals = dataset["signals"][selected, :, channel_idx]
    times = dataset["times"][selected]
    measurement_indices = np.arange(signals.shape[1])

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 5),
        sharey=True,
        constrained_layout=True,
    )

    for row_idx, class_id in enumerate(class_ids):
        color = PLOT_COLORS[int(class_id)]
        label = CLASS_LABELS[int(class_id)]
        axes[0].plot(
            measurement_indices,
            signals[row_idx],
            linewidth=1.3,
            color=color,
            label=label,
        )
        axes[1].plot(
            times[row_idx],
            signals[row_idx],
            linewidth=1.3,
            color=color,
            label=label,
        )

    axes[0].set_title("Sensorwerte nach Messindex")
    axes[0].set_xlabel("Messindex")
    axes[0].set_ylabel(f"Signalwert (Sensor {channel_idx + 1})")

    axes[1].set_xlim(limits_with_padding(times)[0], limits_with_padding(times)[1])
    axes[1].set_title("Dieselben Messwerte auf der realen Zeitachse")
    axes[1].set_xlabel("Zeit in s")

    for ax in axes:
        ax.grid(True, alpha=0.25)
        use_ascii_tick_labels(ax)
        show_y_tick_labels(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=6)
    fig.suptitle(title, fontsize=15)
    output_pdf = save_figure(fig, output_path)
    plt.close(fig)
    return output_pdf


def plot_time_critical_datasets() -> tuple[Path, Path]:
    """Create matching figures for strict and weak-cue datasets."""
    strict_path = plot_time_critical_dataset(
        STRICT_DATASET_PATH,
        TIME_CRITICAL_FIGURE_DIR / "toy_dataset_time_critical.pdf",
        "Zeitkritischer Kontroll-Datensatz: nur Zeitabstände als Klassenhinweis",
    )
    weak_path = plot_time_critical_dataset(
        WEAK_CUES_DATASET_PATH,
        TIME_CRITICAL_FIGURE_DIR
        / "toy_dataset_time_critical_weak_signal_cues.pdf",
        "Zeitkritischer Datensatz mit schwachen Signalhinweisen",
    )
    return strict_path, weak_path
