"""Visualization of the strongly irregular sine-frequency dataset."""

from pathlib import Path

import numpy as np

from ..common import PLOT_COLORS, plt, save_figure, use_ascii_tick_labels


FREQUENCY_DATASET_PATH = Path(
    "data/processed/toy/frequency/"
    "toy_dataset_sine_frequency_strong_irregular_3s.npz"
)
FREQUENCY_FIGURE_PATH = Path(
    "figures/toy/frequency/"
    "toy_dataset_sine_frequency_strong_irregular_3s.pdf"
)
FREQUENCY_INDEX_FIGURE_PATH = Path(
    "figures/toy/frequency/"
    "toy_dataset_sine_frequency_strong_irregular_3s_measurement_index.pdf"
)
FREQUENCY_SWEEP_DIR = Path("data/processed/toy/frequency/irregularity_sweep")
FREQUENCY_SWEEP_FIGURE_PATH = Path(
    "figures/toy/frequency/toy_dataset_sine_frequency_irregularity_sweep.pdf"
)


def _sampling_title(dataset: dict[str, np.ndarray]) -> str:
    strength = str(dataset.get("sampling_strength", np.array("strong")).item())
    labels = {
        "moderate": "moderat irregulärer",
        "strong": "stark irregulärer",
        "extreme": "extrem irregulärer",
    }
    return labels.get(strength, "irregulärer")


def _load_frequency_dataset(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Run src.data.toy.generate_frequency first."
        )

    required_keys = {
        "times",
        "delta_times",
        "signals",
        "lengths",
        "labels",
        "class_frequencies_hz",
        "amplitude",
        "duration_seconds",
    }
    with np.load(path) as loaded:
        missing = required_keys.difference(loaded.files)
        if missing:
            raise ValueError(f"Dataset is missing keys: {sorted(missing)}")
        return {key: loaded[key] for key in loaded.files}


def plot_frequency_dataset(
    dataset_path: Path = FREQUENCY_DATASET_PATH,
    output_path: Path = FREQUENCY_FIGURE_PATH,
) -> Path:
    """Plot one irregularly sampled example for each frequency class."""
    dataset = _load_frequency_dataset(dataset_path)
    labels = dataset["labels"]
    frequencies = dataset["class_frequencies_hz"]
    amplitude = float(dataset["amplitude"])
    duration = float(dataset["duration_seconds"])
    sampling_title = _sampling_title(dataset)

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(14, 7.5),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    class_axes = list(axes.flat)
    continuous_times = np.linspace(0.0, duration, 1500)

    for class_id, (ax, frequency) in enumerate(zip(class_axes, frequencies)):
        sample_idx = int(np.flatnonzero(labels == class_id)[0])
        length = int(dataset["lengths"][sample_idx])
        times = dataset["times"][sample_idx, :length]
        signal = dataset["signals"][sample_idx, :length, 0]
        continuous_signal = amplitude * np.sin(
            2.0 * np.pi * frequency * continuous_times
        )
        color = PLOT_COLORS[class_id]

        ax.plot(
            continuous_times,
            continuous_signal,
            color="#8C8C8C",
            linewidth=1.1,
            label="Kontinuierlicher Sinus",
        )
        ax.scatter(
            times,
            signal,
            color=color,
            edgecolor="black",
            linewidth=0.35,
            s=25,
            zorder=3,
            label="Irreguläre Messpunkte",
        )
        ax.set_xlim(0.0, duration)
        ax.set_ylim(-1.15 * amplitude, 1.15 * amplitude)
        ax.set_title(f"Frequenz: {frequency:g} Hz ({length} Messpunkte)")
        ax.set_xlabel("Zeit in s")
        ax.set_ylabel("Signalwert")
        ax.grid(alpha=0.25)
        use_ascii_tick_labels(ax)

    handles, legend_labels = class_axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center", ncol=2)

    fig.suptitle(
        f"Frequenzklassen bei {sampling_title} Abtastung",
        fontsize=15,
    )
    output_pdf = save_figure(fig, output_path)
    plt.close(fig)
    return output_pdf


def plot_frequency_measurement_indices(
    dataset_path: Path = FREQUENCY_DATASET_PATH,
    output_path: Path = FREQUENCY_INDEX_FIGURE_PATH,
) -> Path:
    """Plot the same class examples against their measurement indices."""
    dataset = _load_frequency_dataset(dataset_path)
    labels = dataset["labels"]
    frequencies = dataset["class_frequencies_hz"]
    amplitude = float(dataset["amplitude"])
    max_length = int(dataset["lengths"].max())

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(14, 7.5),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )

    for class_id, (ax, frequency) in enumerate(zip(axes.flat, frequencies)):
        # Derselbe erste Datensatzindex pro Klasse wird auch in der Darstellung
        # auf der realen Zeitachse verwendet.
        sample_idx = int(np.flatnonzero(labels == class_id)[0])
        length = int(dataset["lengths"][sample_idx])
        signal = dataset["signals"][sample_idx, :length, 0]
        measurement_indices = np.arange(length)
        color = PLOT_COLORS[class_id]

        ax.plot(
            measurement_indices,
            signal,
            color=color,
            linewidth=1.2,
            marker="o",
            markersize=4.5,
            markeredgecolor="black",
            markeredgewidth=0.35,
        )
        ax.set_xlim(0, max_length - 1)
        ax.set_ylim(-1.15 * amplitude, 1.15 * amplitude)
        ax.set_title(f"Frequenz: {frequency:g} Hz ({length} Messpunkte)")
        ax.set_xlabel("Messindex")
        ax.set_ylabel("Signalwert")
        ax.grid(alpha=0.25)
        use_ascii_tick_labels(ax)

    fig.suptitle("Dieselben Sinussignale über dem Messindex", fontsize=15)
    output_pdf = save_figure(fig, output_path)
    plt.close(fig)
    return output_pdf


def plot_frequency_datasets(
    dataset_path: Path = FREQUENCY_DATASET_PATH,
    output_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Create the time-axis overview and matching measurement-index plot."""
    if output_dir is None:
        output_dir = FREQUENCY_FIGURE_PATH.parent
    file_stem = dataset_path.stem
    return (
        plot_frequency_dataset(
            dataset_path=dataset_path,
            output_path=output_dir / f"{file_stem}.pdf",
        ),
        plot_frequency_measurement_indices(
            dataset_path=dataset_path,
            output_path=output_dir / f"{file_stem}_measurement_index.pdf",
        ),
    )


def plot_frequency_irregularity_sweep(
    dataset_dir: Path = FREQUENCY_SWEEP_DIR,
    output_path: Path = FREQUENCY_SWEEP_FIGURE_PATH,
) -> Path:
    """Compare signals, sequence lengths, and gaps across all sweep levels."""
    paths = [
        dataset_dir
        / f"toy_dataset_sine_frequency_irregularity_level_{level}_3s.npz"
        for level in range(10)
    ]
    datasets = [_load_frequency_dataset(path) for path in paths]

    fig = plt.figure(figsize=(15, 9.5), constrained_layout=True)
    grid = fig.add_gridspec(3, 10, height_ratios=(1.0, 1.0, 1.15))
    signal_axes = [
        fig.add_subplot(grid[row, 2 * column : 2 * column + 2])
        for row in range(2)
        for column in range(5)
    ]
    length_ax = fig.add_subplot(grid[2, :5])
    delta_ax = fig.add_subplot(grid[2, 5:])
    frequency = 2.0

    for level, (ax, dataset) in enumerate(zip(signal_axes, datasets)):
        frequencies = dataset["class_frequencies_hz"]
        class_id = int(np.flatnonzero(np.isclose(frequencies, frequency))[0])
        class_indices = np.flatnonzero(dataset["labels"] == class_id)
        class_lengths = dataset["lengths"][class_indices]
        median_length = float(np.median(class_lengths))
        sample_idx = int(
            class_indices[np.argmin(np.abs(class_lengths - median_length))]
        )
        length = int(dataset["lengths"][sample_idx])
        times = dataset["times"][sample_idx, :length]
        signal = dataset["signals"][sample_idx, :length, 0]
        continuous_times = np.linspace(0.0, 3.0, 1200)

        ax.plot(
            continuous_times,
            np.sin(2.0 * np.pi * frequency * continuous_times),
            color="#8C8C8C",
            linewidth=1.0,
        )
        ax.scatter(
            times,
            signal,
            color=PLOT_COLORS[level % len(PLOT_COLORS)],
            edgecolor="black",
            linewidth=0.3,
            s=22,
            zorder=3,
        )
        ax.set_title(f"Stufe {level}: {length} Messpunkte")
        ax.set_xlim(0.0, 3.0)
        ax.set_ylim(-1.15, 1.15)
        ax.set_xlabel("Zeit in s")
        ax.set_ylabel("Signalwert")
        ax.grid(alpha=0.25)
        use_ascii_tick_labels(ax)

    level_labels = [str(level) for level in range(10)]
    length_groups = [dataset["lengths"] for dataset in datasets]
    length_ax.boxplot(
        length_groups,
        tick_labels=level_labels,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.2},
        boxprops={"facecolor": "#4664AA", "alpha": 0.75},
    )
    length_ax.set_title("Messpunktzahl pro Signal")
    length_ax.set_xlabel("Irregularitätsstufe")
    length_ax.set_ylabel("Anzahl Messpunkte")
    length_ax.grid(axis="y", alpha=0.25)
    use_ascii_tick_labels(length_ax)
    length_ax.set_xticks(np.arange(1, 11), level_labels)

    delta_groups = [
        np.concatenate(
            [
                dataset["delta_times"][sample_idx, 1:length]
                for sample_idx, length in enumerate(dataset["lengths"])
            ]
        )
        for dataset in datasets
    ]
    delta_ax.boxplot(
        delta_groups,
        tick_labels=level_labels,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.2},
        boxprops={"facecolor": "#A3107C", "alpha": 0.75},
    )
    delta_ax.set_title("Verteilung der Zeitabstände")
    delta_ax.set_xlabel("Irregularitätsstufe")
    delta_ax.set_ylabel(r"Zeitabstand $\Delta t$ in s")
    delta_ax.grid(axis="y", alpha=0.25)
    use_ascii_tick_labels(delta_ax)
    delta_ax.set_xticks(np.arange(1, 11), level_labels)

    fig.suptitle(
        "Frequenzdatensatz mit zunehmender Irregularität und Sparsität",
        fontsize=15,
    )
    output_pdf = save_figure(fig, output_path)
    plt.close(fig)
    return output_pdf
