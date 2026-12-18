"""Class examples and basic time-gap plots."""

from pathlib import Path

import numpy as np

from src.data.toy.trajectories import get_class_name
from ..common import (
    CLASS_EXAMPLES_PATH,
    DELTA_TIMES_PATH,
    PLOT_COLORS,
    limits_with_padding,
    plt,
    save_figure,
    show_y_tick_labels,
    use_ascii_tick_labels,
)


def plot_class_examples(
    times: np.ndarray,
    signals: np.ndarray,
    labels: np.ndarray,
    channel_names: np.ndarray,
    output_path: Path = CLASS_EXAMPLES_PATH,
    lengths: np.ndarray | None = None,
    title: str = "Toy-Datensatz: ein Sample pro Aktivitaetsklasse",
    n_cols: int = 2,
) -> None:
    """Plot one example sample per class with all channels."""
    # Jede Klasse bekommt ein eigenes Subplot.
    class_ids = sorted(np.unique(labels))
    if n_cols < 1:
        raise ValueError("n_cols must be positive")
    n_rows = int(np.ceil(len(class_ids) / n_cols))

    # Die Kanalnamen kommen direkt aus dem Datensatz, z.B. sensor_1.
    channel_names = [str(name) for name in channel_names]

    selected_indices = [
        int(np.where(labels == class_id)[0][0]) for class_id in class_ids
    ]
    if lengths is None:
        lengths = np.full(len(labels), times.shape[1], dtype=np.int64)

    # Fuer variable Sequenzlaengen werden nur echte Messpunkte fuer gemeinsame
    # Achsengrenzen und Kurven verwendet; Padding bleibt unsichtbar.
    selected_times = np.concatenate(
        [times[idx, : int(lengths[idx])] for idx in selected_indices]
    )
    selected_signals = np.concatenate(
        [signals[idx, : int(lengths[idx])] for idx in selected_indices],
        axis=0,
    )
    x_limits = limits_with_padding(selected_times)
    y_limits = limits_with_padding(selected_signals)

    # Alle Subplots verwenden dieselben Skalen, damit die Klassen vergleichbar sind.
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(14, 10),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    axes = np.asarray(axes).reshape(-1)

    for ax, class_id in zip(axes, class_ids):
        # Erstes Sample der jeweiligen Klasse als repraesentatives Beispiel nehmen.
        sample_idx = int(np.where(labels == class_id)[0][0])
        length = int(lengths[sample_idx])

        for channel_idx, channel_name in enumerate(channel_names):
            # Die echte Zeitachse zeigt das irregular sampling besser als der Index.
            ax.plot(
                times[sample_idx, :length],
                signals[sample_idx, :length, channel_idx],
                linewidth=1.2,
                label=channel_name,
                color=PLOT_COLORS[channel_idx % len(PLOT_COLORS)],
            )

        ax.set_title(f"{class_id}: {get_class_name(int(class_id))}")
        ax.set_xlabel("Zeit in s")
        ax.set_ylabel("synthetischer Signalwert")
        ax.set_xlim(x_limits)
        ax.set_ylim(y_limits)
        ax.grid(True, alpha=0.25)
        use_ascii_tick_labels(ax)
        show_y_tick_labels(ax)

    for ax in axes[len(class_ids) :]:
        ax.axis("off")

    # Eine gemeinsame Legende spart Platz in den einzelnen Subplots.
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center", ncol=6)
    fig.suptitle(title, fontsize=16)

    # Danach die Figure schliessen, damit keine Matplotlib-Ressourcen offen bleiben.
    save_figure(fig, output_path)
    plt.close(fig)


def plot_delta_times(
    delta_times: np.ndarray,
    output_path: Path = DELTA_TIMES_PATH,
    title: str = "Zeitabstände bei moderat unregelmäßiger Abtastung",
    lengths: np.ndarray | None = None,
    x_limits: tuple[float, float] | None = None,
) -> None:
    """Plot the distribution of time differences between measurements."""
    # Der erste Wert jedes Samples ist 0. Bei variablen Sequenzlaengen werden
    # ausserdem die nachfolgenden Padding-Werte nicht in das Histogramm aufgenommen.
    if lengths is None:
        plotted_delta_times = delta_times[:, 1:].reshape(-1)
    else:
        plotted_delta_times = np.concatenate(
            [
                delta_times[sample_idx, 1 : int(length)]
                for sample_idx, length in enumerate(lengths)
            ]
        )

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.hist(
        plotted_delta_times,
        bins=40,
        range=x_limits,
        color=PLOT_COLORS[0],
        edgecolor="white",
    )
    ax.set_title(title)
    ax.set_xlabel("Zeitabstand in s")
    ax.set_ylabel("Anzahl")
    if x_limits is not None:
        ax.set_xlim(x_limits)
    ax.grid(True, axis="y", alpha=0.25)
    use_ascii_tick_labels(ax)
    show_y_tick_labels(ax)

    save_figure(fig, output_path)
    plt.close(fig)
