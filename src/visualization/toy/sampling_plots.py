"""Sampling-pattern and irregularity comparison plots."""

from pathlib import Path

import numpy as np

from src.data.toy.sampling import irregular_time
from src.data.toy.trajectories import get_class_name, get_trajectory_params
from ..common import (
    CONTINUOUS_REFERENCE_POINTS,
    DATASET_PATH,
    FIXED_DURATION_COMPARISON_PATH,
    FuncFormatter,
    IRREGULARITY_COMPARISON_PATH,
    MODERATE_3S_DATASET_PATH,
    PLOT_COLORS,
    REGULAR_3S_DATASET_PATH,
    RUNNING_SIGNAL_COMPARISON_PATH,
    SAMPLING_COMPARISON_PATH,
    STRONG_3S_DATASET_PATH,
    limits_with_padding,
    plt,
    save_figure,
    show_y_tick_labels,
    use_ascii_tick_labels,
)


def _running_reference_signal(t: np.ndarray) -> np.ndarray:
    """Create a noise-free signal similar to one running channel."""
    params = get_trajectory_params(3)
    frequency = params["frequency"]
    amplitude = params["amplitude"]

    # Aehnlich zur ersten Kanalgruppe im Toy-Datensatz:
    # Grundschwingung plus kleine harmonische Komponente, aber ohne Rauschen.
    primary_wave = np.sin(2 * np.pi * frequency * t)
    primary_harmonic = 0.15 * np.sin(4 * np.pi * frequency * t)
    return amplitude * (primary_wave + primary_harmonic)


def plot_sampling_comparison(
    output_path: Path = SAMPLING_COMPARISON_PATH,
    seq_len: int = 100,
    seed: int = 7,
) -> None:
    """Compare regular sampling, irregular sampling and interpolation."""
    rng = np.random.default_rng(seed)

    # Die irregulaeren Zeitpunkte entsprechen der Beta-Verteilung aus dem Datensatz.
    # Bei 100 Zeitpunkten ergibt sich typischerweise eine Dauer von etwa 7 Sekunden.
    irregular_times = irregular_time(seq_len, rng=rng)
    duration = float(irregular_times[-1])

    # Regulare Zeitpunkte dienen als gemeinsames Zielraster mit derselben Dauer.
    regular_times = np.linspace(0.0, duration, seq_len)
    regular_signal = _running_reference_signal(regular_times)
    irregular_signal = _running_reference_signal(irregular_times)

    # In vielen ML-Pipelines werden irregulare Messungen wieder auf ein
    # aequidistantes Raster interpoliert. Hier wird lineare Interpolation genutzt.
    interpolated_signal = np.interp(
        regular_times,
        irregular_times,
        irregular_signal,
    )

    y_limits = limits_with_padding(
        np.concatenate([regular_signal, irregular_signal, interpolated_signal])
    )

    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)

    ax.plot(
        regular_times,
        regular_signal,
        marker="o",
        markersize=2.5,
        linewidth=1.2,
        label="regulaer abgetastet",
        color=PLOT_COLORS[1],
        alpha=0.8,
    )

    ax.plot(
        irregular_times,
        irregular_signal,
        marker="o",
        markersize=2.5,
        linewidth=1.2,
        label="unregelmaessig abgetastet",
        color=PLOT_COLORS[0],
    )

    ax.plot(
        regular_times,
        interpolated_signal,
        marker="o",
        markersize=2.5,
        linewidth=1.4,
        linestyle="--",
        label="interpoliert auf regulaeres Raster",
        color=PLOT_COLORS[3],
    )

    ax.set_title("Vergleich von regulaerer und unregelmaessiger Abtastung")
    ax.set_xlabel("Zeit in s")
    ax.set_ylabel("Signalwert")
    ax.set_ylim(y_limits)
    ax.grid(True, alpha=0.25)
    ax.legend()
    use_ascii_tick_labels(ax)
    show_y_tick_labels(ax)

    save_figure(fig, output_path)
    plt.close(fig)


def _plot_irregularity_figure(
    first_dt: np.ndarray,
    second_dt: np.ndarray,
    first_times: np.ndarray,
    second_times: np.ndarray,
    first_label: str,
    second_label: str,
    title: str,
    output_path: Path,
    duration_limit: float | None = None,
    regular_times: np.ndarray | None = None,
) -> None:
    """Draw the shared layout used by both irregularity comparisons."""
    fig = plt.figure(figsize=(13, 8), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15])
    axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, :]),
    ]

    bins = np.linspace(
        0.0,
        max(float(first_dt.max()), float(second_dt.max())),
        45,
    )
    for values, label, color, alpha in (
        (first_dt, first_label, PLOT_COLORS[0], 0.7),
        (second_dt, second_label, PLOT_COLORS[3], 0.6),
    ):
        axes[0].hist(
            values,
            bins=bins,
            alpha=alpha,
            label=label,
            color=color,
            edgecolor="white",
        )
    axes[0].set_title("Verteilung der Zeitabstände")
    axes[0].set_xlabel("delta_t in s")
    axes[0].set_ylabel("Anzahl")
    axes[0].legend()
    axes[0].grid(True, axis="y", alpha=0.25)
    use_ascii_tick_labels(axes[0])
    show_y_tick_labels(axes[0])

    event_times = [first_times, second_times]
    event_offsets = [1, 0]
    event_colors = [PLOT_COLORS[0], PLOT_COLORS[3]]
    event_labels = [
        f"{first_label} ({len(first_times)} Punkte)",
        f"{second_label} ({len(second_times)} Punkte)",
    ]
    if regular_times is not None:
        event_times.insert(0, regular_times)
        event_offsets = [2, 1, 0]
        event_colors.insert(0, PLOT_COLORS[1])
        event_labels.insert(0, f"regular ({len(regular_times)} Punkte)")

    axes[1].eventplot(
        event_times,
        lineoffsets=event_offsets,
        linelengths=0.75,
        colors=event_colors,
    )
    axes[1].xaxis.set_major_formatter(
        FuncFormatter(lambda value, _position: f"{value:g}")
    )
    axes[1].set_yticks(event_offsets)
    axes[1].set_yticklabels(event_labels)
    if duration_limit is not None:
        axes[1].set_xlim(0.0, duration_limit)
    axes[1].set_title("Messzeitpunkte eines Beispielsignals")
    axes[1].set_xlabel("Zeit in s")
    axes[1].grid(True, axis="x", alpha=0.25)

    reference_duration = (
        duration_limit
        if duration_limit is not None
        else max(float(first_times[-1]), float(second_times[-1]))
    )
    continuous_times = np.linspace(
        0.0,
        reference_duration,
        CONTINUOUS_REFERENCE_POINTS,
    )
    axes[2].plot(
        continuous_times,
        _running_reference_signal(continuous_times),
        linewidth=1.8,
        label="kontinuierliches Signal",
        color=PLOT_COLORS[6],
        alpha=0.85,
    )
    sampled_signals = [
        (first_times, first_label, PLOT_COLORS[0], "o", 2.2, "-"),
        (second_times, second_label, PLOT_COLORS[3], "x", 2.6, "-"),
    ]
    if regular_times is not None:
        sampled_signals.insert(
            0,
            (regular_times, "regular", PLOT_COLORS[1], "s", 2.0, "-"),
        )

    for times, label, color, marker, marker_size, linestyle in sampled_signals:
        axes[2].plot(
            times,
            _running_reference_signal(times),
            linewidth=1.1,
            linestyle=linestyle,
            marker=marker,
            markersize=marker_size,
            label=label,
            color=color,
            alpha=0.85,
        )
    if duration_limit is not None:
        axes[2].set_xlim(0.0, duration_limit)
    axes[2].set_title(
        "Kontinuierliches Sinussignal mit regulärer und unregelmäßiger Abtastung"
    )
    axes[2].set_xlabel("Zeit in s")
    axes[2].set_ylabel("Signalwert")
    axes[2].grid(True, alpha=0.25)
    axes[2].legend()
    use_ascii_tick_labels(axes[2])
    show_y_tick_labels(axes[2])

    fig.suptitle(title, fontsize=15)
    save_figure(fig, output_path)
    plt.close(fig)


def plot_irregularity_comparison(
    regular_irregular_path: Path = DATASET_PATH,
    strong_irregular_path: Path = Path(
        "data/processed/toy/toy_dataset_strong_irregular.npz"
    ),
    output_path: Path = IRREGULARITY_COMPARISON_PATH,
    sample_idx: int = 0,
) -> None:
    """Compare the original irregular sampling with the stronger variant."""
    if not strong_irregular_path.exists():
        raise FileNotFoundError(
            f"Strong irregular dataset not found: {strong_irregular_path}. "
            "Generate the strong-irregular dataset first."
        )

    original = np.load(regular_irregular_path)
    strong = np.load(strong_irregular_path)
    _plot_irregularity_figure(
        first_dt=original["delta_times"][:, 1:].reshape(-1),
        second_dt=strong["delta_times"][:, 1:].reshape(-1),
        first_times=original["times"][sample_idx],
        second_times=strong["times"][sample_idx],
        first_label="bisher irregular",
        second_label="strong irregular",
        title="Vergleich der Sampling-Unregelmäßigkeit",
        output_path=output_path,
    )


def plot_running_signal_comparison(
    original_path: Path = DATASET_PATH,
    strong_irregular_path: Path = Path("data/processed/toy/toy_dataset_strong_irregular.npz"),
    strong_interpolated_path: Path = Path(
        "data/processed/toy/toy_dataset_strong_irregular_interpolated.npz"
    ),
    output_path: Path = RUNNING_SIGNAL_COMPARISON_PATH,
    class_id: int = 3,
    channel_idx: int = 0,
) -> None:
    """Compare running signals from original, strong irregular and interpolated data."""
    for path in (original_path, strong_irregular_path, strong_interpolated_path):
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

    original = np.load(original_path)
    strong = np.load(strong_irregular_path)
    strong_interpolated = np.load(strong_interpolated_path)

    datasets = [
        ("bisher irregular", original, PLOT_COLORS[0], "-"),
        ("strong irregular", strong, PLOT_COLORS[3], "-"),
        ("strong irregular interpoliert", strong_interpolated, PLOT_COLORS[1], "--"),
    ]

    selected = []
    for label, dataset, color, linestyle in datasets:
        matching_indices = np.where(dataset["labels"] == class_id)[0]
        if len(matching_indices) == 0:
            raise ValueError(f"No sample found for class_id={class_id} in {label}")
        sample_idx = int(matching_indices[0])
        selected.append(
            {
                "label": label,
                "times": dataset["times"][sample_idx],
                "signal": dataset["signals"][sample_idx, :, channel_idx],
                "color": color,
                "linestyle": linestyle,
            }
        )

    all_times = np.concatenate([item["times"] for item in selected])
    all_signals = np.concatenate([item["signal"] for item in selected])
    x_limits = limits_with_padding(all_times)
    y_limits = limits_with_padding(all_signals)

    fig, axes = plt.subplots(
        len(selected),
        1,
        figsize=(11, 8),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )

    for ax, item in zip(axes, selected):
        ax.plot(
            item["times"],
            item["signal"],
            marker="o",
            markersize=2.7,
            linewidth=1.2,
            linestyle=item["linestyle"],
            color=item["color"],
        )
        ax.set_title(item["label"])
        ax.set_ylabel("Signalwert")
        ax.set_xlim(x_limits)
        ax.set_ylim(y_limits)
        ax.grid(True, alpha=0.25)
        use_ascii_tick_labels(ax)
        show_y_tick_labels(ax)

    axes[-1].set_xlabel("Zeit in s")
    fig.suptitle(
        f"Signalvergleich fuer {get_class_name(class_id)} "
        f"(sensor_{channel_idx + 1})",
        fontsize=15,
    )

    save_figure(fig, output_path)
    plt.close(fig)


def _load_variable_length_dataset(path: Path) -> dict[str, np.ndarray]:
    """Load a generated dataset that contains real sequence lengths."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Generate the 3-second datasets first."
        )

    loaded = np.load(path)
    if "lengths" not in loaded.files:
        raise ValueError(f"Dataset does not contain lengths: {path}")
    return {key: loaded[key] for key in loaded.files}


def _select_class_sample(
    dataset: dict[str, np.ndarray],
    class_id: int,
    channel_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the unpadded time and signal values of one class example."""
    matching_indices = np.where(dataset["labels"] == class_id)[0]
    if len(matching_indices) == 0:
        raise ValueError(f"No sample found for class_id={class_id}")

    sample_idx = int(matching_indices[0])
    length = int(dataset["lengths"][sample_idx])
    return (
        dataset["times"][sample_idx, :length],
        dataset["signals"][sample_idx, :length, channel_idx],
    )


def plot_fixed_duration_comparison(
    moderate_path: Path = MODERATE_3S_DATASET_PATH,
    strong_path: Path = STRONG_3S_DATASET_PATH,
    output_path: Path = FIXED_DURATION_COMPARISON_PATH,
    class_id: int = 3,
    channel_idx: int = 0,
    regular_path: Path = REGULAR_3S_DATASET_PATH,
) -> None:
    """Compare both fixed-duration datasets with the shared plot layout."""
    regular = _load_variable_length_dataset(regular_path)
    moderate = _load_variable_length_dataset(moderate_path)
    strong = _load_variable_length_dataset(strong_path)
    regular_times, _ = _select_class_sample(
        regular,
        class_id,
        channel_idx,
    )
    moderate_times, _ = _select_class_sample(
        moderate,
        class_id,
        channel_idx,
    )
    strong_times, _ = _select_class_sample(
        strong,
        class_id,
        channel_idx,
    )

    def valid_delta_times(dataset: dict[str, np.ndarray]) -> np.ndarray:
        return np.concatenate(
            [
                dataset["delta_times"][idx, 1 : int(length)]
                for idx, length in enumerate(dataset["lengths"])
            ]
        )

    _plot_irregularity_figure(
        first_dt=valid_delta_times(moderate),
        second_dt=valid_delta_times(strong),
        first_times=moderate_times,
        second_times=strong_times,
        first_label="irregular",
        second_label="strong irregular",
        title="Vergleich der Sampling-Unregelmäßigkeit",
        output_path=output_path,
        duration_limit=3.0,
        regular_times=regular_times,
    )
