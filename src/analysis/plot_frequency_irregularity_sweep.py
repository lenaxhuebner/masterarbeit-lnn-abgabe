"""Plot AutoNCP and LSTM performance across frequency sampling levels."""

from pathlib import Path
import json

import numpy as np

from src.visualization.common import plt, save_figure, use_ascii_tick_labels


RESULTS_DIR = Path("results/toy/runs/frequency/irregularity_sweep")
DATASET_DIR = Path("data/processed/toy/frequency/irregularity_sweep")
OUTPUT_PATH = Path(
    "figures/toy/frequency/results/"
    "model_comparison_frequency_irregularity_sweep.pdf"
)
MODELS = {
    "lstm": ("LSTM", "#4664AA"),
    "cfc_autoncp": ("CfC-AutoNCP", "#8CB63C"),
    "ltc": ("LTC", "#A3107C"),
}


def _latest_summary(
    level: int,
    model_name: str,
) -> dict[str, object] | None:
    directory = RESULTS_DIR / f"level_{level}" / model_name
    paths = sorted(directory.glob(f"{model_name}_seeds_*_summary.json"))
    if not paths:
        return None
    with paths[-1].open(encoding="utf-8") as file:
        return json.load(file)


def _sampling_statistics(level: int) -> tuple[float, float]:
    path = DATASET_DIR / (
        f"toy_dataset_sine_frequency_irregularity_level_{level}_3s.npz"
    )
    with np.load(path) as dataset:
        lengths = dataset["lengths"]
        gaps = np.concatenate(
            [
                dataset["delta_times"][sample_idx, 1:length]
                for sample_idx, length in enumerate(lengths)
            ]
        )
    return float(lengths.mean()), float(gaps.std() / gaps.mean())


def _plot_metric(
    ax: plt.Axes,
    levels: np.ndarray,
    summaries: dict[str, list[dict[str, object] | None]],
    mean_key: str,
    std_key: str,
    run_key: str,
    title: str,
) -> None:
    for model_name, (label, color) in MODELS.items():
        model_summaries = summaries[model_name]
        available = [
            (level, summary)
            for level, summary in zip(levels, model_summaries)
            if summary is not None
        ]
        means = np.full(len(levels), np.nan)
        standard_deviations = np.full(len(levels), np.nan)
        for level, summary in available:
            means[level] = float(summary[mean_key])
            standard_deviations[level] = float(summary[std_key])
        ax.errorbar(
            levels,
            means,
            yerr=standard_deviations,
            color=color,
            marker="o",
            markersize=6,
            linewidth=2,
            capsize=4,
            label=label,
            zorder=3,
        )
        for level, summary in available:
            run_values = [float(run[run_key]) for run in summary["runs"]]
            offsets = np.linspace(-0.055, 0.055, len(run_values))
            ax.scatter(
                level + offsets,
                run_values,
                color=color,
                edgecolor="black",
                linewidth=0.35,
                s=24,
                alpha=0.7,
                zorder=4,
            )

    ax.set_title(title)
    ax.set_xlabel("Irregularitätsstufe")
    ax.set_ylabel(title)
    ax.set_xticks(levels)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    use_ascii_tick_labels(ax)
    ax.set_xticks(levels, [str(level) for level in levels])


def _plot_frequency_irregularity_sweep_legacy() -> Path:
    """Create the metric and sampling comparison for all seven levels."""
    levels = np.arange(10)
    summaries = {
        model_name: [_latest_summary(level, model_name) for level in levels]
        for model_name in MODELS
    }
    sampling_statistics = [_sampling_statistics(level) for level in levels]
    mean_lengths = [statistics[0] for statistics in sampling_statistics]
    gap_variations = [statistics[1] for statistics in sampling_statistics]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 4.8),
        constrained_layout=True,
    )
    _plot_metric(
        axes[0],
        levels,
        summaries,
        "test_accuracy_mean",
        "test_accuracy_std",
        "test_accuracy",
        "Test-Accuracy",
    )
    _plot_metric(
        axes[1],
        levels,
        summaries,
        "test_f1_macro_mean",
        "test_f1_macro_std",
        "test_f1_macro",
        "Test Macro-F1",
    )
    axes[0].legend(loc="lower left")

    length_line = axes[2].plot(
        levels,
        mean_lengths,
        color="#4664AA",
        marker="o",
        linewidth=2,
        label="Mittlere Messpunktzahl",
    )[0]
    axes[2].set_title("Sampling-Eigenschaften")
    axes[2].set_xlabel("Irregularitätsstufe")
    axes[2].set_ylabel("Mittlere Messpunktzahl", color="#4664AA")
    axes[2].tick_params(axis="y", labelcolor="#4664AA")
    axes[2].set_xticks(levels)
    axes[2].grid(alpha=0.25)
    use_ascii_tick_labels(axes[2])
    axes[2].set_xticks(levels, [str(level) for level in levels])

    variation_ax = axes[2].twinx()
    variation_line = variation_ax.plot(
        levels,
        gap_variations,
        color="#A3107C",
        marker="s",
        linewidth=2,
        label=r"Variationskoeffizient $\Delta t$",
    )[0]
    variation_ax.set_ylabel(
        r"Variationskoeffizient $\Delta t$",
        color="#A3107C",
    )
    variation_ax.tick_params(axis="y", labelcolor="#A3107C")
    use_ascii_tick_labels(variation_ax)
    axes[2].legend(
        handles=[length_line, variation_line],
        loc="center left",
    )

    fig.suptitle(
        "Modellleistung bei zunehmender Irregularität und Sparsität",
        fontsize=14,
    )
    output_pdf = save_figure(fig, OUTPUT_PATH)
    plt.close(fig)
    return output_pdf


def _plot_macro_f1_percent(
    ax: plt.Axes,
    levels: np.ndarray,
    summaries: dict[str, list[dict[str, object] | None]],
) -> None:
    for model_name, (label, color) in MODELS.items():
        means = np.full(len(levels), np.nan)
        standard_deviations = np.full(len(levels), np.nan)
        available = [
            (level, summary)
            for level, summary in zip(levels, summaries[model_name])
            if summary is not None
        ]
        for level, summary in available:
            means[level] = 100 * float(summary["test_f1_macro_mean"])
            standard_deviations[level] = (
                100 * float(summary["test_f1_macro_std"])
            )
        ax.errorbar(
            levels,
            means,
            yerr=standard_deviations,
            color=color,
            marker="D",
            markersize=4,
            linewidth=1.5,
            capsize=3,
            label=label,
            zorder=3,
            clip_on=False,
        )
        for level, summary in available:
            seed_values = [
                100 * float(run["test_f1_macro"])
                for run in summary["runs"]
            ]
            offsets = np.linspace(-0.055, 0.055, len(seed_values))
            ax.scatter(
                level + offsets,
                seed_values,
                color=color,
                edgecolor="black",
                linewidth=0.35,
                s=18,
                alpha=0.8,
                zorder=4,
                clip_on=False,
            )

    ax.set_title("Test-Macro-F1")
    ax.set_ylabel("Test-Macro-F1 in %")
    ax.set_ylim(0.0, 100.0)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.grid(alpha=0.25)
    use_ascii_tick_labels(ax)


def plot_frequency_irregularity_sweep() -> Path:
    """Create the model and sampling comparison for irregularity levels 0-9."""
    levels = np.arange(10)
    summaries = {
        model_name: [_latest_summary(level, model_name) for level in levels]
        for model_name in MODELS
    }
    sampling_statistics = [_sampling_statistics(level) for level in levels]
    mean_lengths = [statistics[0] for statistics in sampling_statistics]
    gap_variations = [statistics[1] for statistics in sampling_statistics]

    with plt.rc_context(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral"],
            "font.size": 12,
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
        }
    ):
        fig, (metric_ax, sampling_ax) = plt.subplots(
            2,
            1,
            figsize=(15 / 2.54, 12.0 / 2.54),
            sharex=True,
        )
        _plot_macro_f1_percent(metric_ax, levels, summaries)
        metric_ax.tick_params(axis="x", labelbottom=False)

        sampling_ax.plot(
            levels,
            mean_lengths,
            color="#404040",
            marker="o",
            markersize=4,
            linewidth=1.5,
        )
        sampling_ax.set_title("Abtastungseigenschaften")
        sampling_ax.set_xlabel("Irregularit\u00e4tsstufe")
        sampling_ax.set_ylabel("Mittlere Paketanzahl", color="#404040")
        sampling_ax.tick_params(axis="y", labelcolor="#404040")
        sampling_ax.set_xticks(levels, [str(level) for level in levels])
        sampling_ax.grid(alpha=0.25)
        use_ascii_tick_labels(sampling_ax)

        variation_ax = sampling_ax.twinx()
        variation_ax.plot(
            levels,
            gap_variations,
            color="#DF9B1B",
            marker="s",
            markersize=4,
            linewidth=1.5,
        )
        variation_ax.set_ylabel(
            r"Variationskoeffizient von $\Delta t$",
            color="#DF9B1B",
        )
        variation_ax.tick_params(axis="y", labelcolor="#DF9B1B")
        use_ascii_tick_labels(variation_ax)

        handles, labels = metric_ax.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.53, 0.985),
            ncol=3,
            frameon=False,
            columnspacing=1.8,
            handlelength=1.8,
            handletextpad=0.6,
        )
        fig.subplots_adjust(
            left=0.14,
            right=0.86,
            bottom=0.13,
            top=0.84,
            hspace=0.34,
        )
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUTPUT_PATH)
        plt.close(fig)
    return OUTPUT_PATH


def main() -> None:
    output_path = plot_frequency_irregularity_sweep()
    print(f"Saved irregularity sweep comparison to: {output_path}")


if __name__ == "__main__":
    main()
