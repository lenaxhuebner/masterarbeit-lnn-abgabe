from pathlib import Path
import argparse
import os

import matplotlib

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib").resolve()))
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.analysis.result_sets import (
    RESULT_SETS,
    load_result_summaries,
)
from src.visualization.common import save_figure


MODEL_COLORS = {
    "CfC": "#009682",
    "CfC AutoNCP": "#8CB63C",
    "CNN-LSTM": "#D57800",
    "LNN prototype": "#4664AA",
    "LTC-Prototyp": "#4664AA",
    "LTC": "#A3107C",
    "LSTM": "#4664AA",
    "GRU": "#8C8C8C",
    "GRU interpolated": "#A22223",
}

SAMPLING_COMPARISON_RESULT_SETS = (
    (
        "regular_3s_variable_noise0p3_parameter_budget_20k_"
        "train100pct_200epochs",
        "Regulär",
    ),
    (
        "irregular_3s_variable_noise0p3_parameter_budget_20k_"
        "train100pct_200epochs",
        "Irregulär",
    ),
    (
        "strong_irregular_3s_variable_noise0p3_parameter_budget_20k_"
        "train100pct_200epochs",
        "Stark irregulär",
    ),
)

SAMPLING_COMPARISON_PATH = Path(
    "figures/toy/fixed_duration_3s/results/model_comparisons/"
    "model_comparison_sampling_regimes_3s_variable_noise0p3_"
    "parameter_budget_20k_train100pct_200epochs.pdf"
)

TIME_CRITICAL_COMBINED_PATH = Path(
    "figures/toy/time_critical/results/"
    "model_comparison_time_critical_combined.pdf"
)

FREQUENCY_IRREGULAR_COMBINED_PATH = Path(
    "figures/toy/frequency/results/"
    "model_comparison_sine_frequency_irregular_combined.pdf"
)


def add_metric_subplot(
    ax: plt.Axes,
    positions: np.ndarray,
    labels: list[str],
    summaries: list[dict],
    mean_key: str,
    run_value_key: str,
    title: str,
) -> None:
    y_min = 0.0
    means = [float(summary[mean_key]) for summary in summaries]
    colors = [MODEL_COLORS[label] for label in labels]
    ax.bar(
        positions,
        means,
        color=colors,
        edgecolor="black",
        linewidth=0.7,
        zorder=2,
    )

    for position, color, mean, summary in zip(
        positions,
        colors,
        means,
        summaries,
    ):
        seed_values = [
            float(run[run_value_key])
            for run in summary["runs"]
        ]
        offsets = np.linspace(-0.10, 0.10, len(seed_values))
        ax.scatter(
            position + offsets,
            seed_values,
            s=48,
            color=color,
            edgecolor="black",
            linewidth=0.5,
            zorder=3,
            clip_on=False,
        )

        ax.text(
            position,
            y_min + 0.55 * (mean - y_min),
            f"{mean:.3f}",
            ha="center",
            va="center",
            fontsize=9,
            color=(
                "white"
                if summary["model_name"] in {"lstm", "ltc"}
                else "black"
            ),
            zorder=4,
        )

    ax.set_title(title)
    ax.set_ylim(y_min, 1.0)
    ax.set_yticks(np.linspace(y_min, 1.0, 6))
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.grid(True, axis="y", alpha=0.25)


def plot_model_comparison(result_set_name: str) -> Path:
    config = RESULT_SETS[result_set_name]
    labeled_summaries = load_result_summaries(result_set_name)
    if not labeled_summaries:
        raise RuntimeError(f"No summaries found for result set: {result_set_name}")

    if result_set_name in {
        "time_critical_strict",
        "time_critical_weak_signal_cues",
    }:
        summaries_by_model = {
            summary["model_name"]: summary
            for _, summary in labeled_summaries
        }
        model_specs = (
            ("lstm", "LSTM", "#4664AA"),
            ("cfc_autoncp", "CfC-AutoNCP", "#8CB63C"),
        )
        positions = np.arange(len(model_specs), dtype=float)
        summaries = [summaries_by_model[name] for name, _, _ in model_specs]
        means = [float(summary["test_accuracy_mean"]) for summary in summaries]

        fig, ax = plt.subplots(figsize=(15 / 2.54, 8.5 / 2.54))
        ax.bar(
            positions,
            means,
            width=0.58,
            color=[color for _, _, color in model_specs],
            edgecolor="black",
            linewidth=0.7,
            zorder=2,
        )
        for position, summary, (_, _, color) in zip(
            positions, summaries, model_specs
        ):
            run_values = [
                float(run["test_accuracy"])
                for run in summary["runs"]
            ]
            offsets = np.linspace(-0.06, 0.06, len(run_values))
            ax.scatter(
                position + offsets,
                run_values,
                s=48,
                color=color,
                edgecolor="black",
                linewidth=0.5,
                zorder=3,
                clip_on=False,
            )

        chance_level = 1 / 6
        ax.axhline(
            chance_level,
            color="#666666",
            linestyle="--",
            linewidth=1.0,
            zorder=1,
        )
        ax.text(
            0.5,
            chance_level + 0.035,
            "Zufallsniveau\n(16,7 %)",
            ha="center",
            va="bottom",
            color="#555555",
            linespacing=1.15,
        )
        ax.set_ylabel("Testgenauigkeit in %")
        ax.set_ylim(0.0, 1.0)
        ticks = np.linspace(0.0, 1.0, 6)
        ax.set_yticks(ticks, [f"{value:.0f}" for value in ticks * 100])
        ax.set_xticks(
            positions,
            [label for _, label, _ in model_specs],
        )
        ax.grid(axis="y", alpha=0.25)
        fig.legend(
            handles=[
                Patch(
                    facecolor="#B0B0B0",
                    edgecolor="black",
                    label="Mittelwert",
                ),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="none",
                    markerfacecolor="#8C8C8C",
                    markeredgecolor="black",
                    label="Einzelner Trainingslauf",
                ),
            ],
            loc="lower center",
            bbox_to_anchor=(0.53, 0.015),
            ncol=2,
            frameon=False,
            columnspacing=1.5,
        )
        config.figure_path.parent.mkdir(parents=True, exist_ok=True)
        save_figure(fig, config.figure_path)
        plt.close(fig)
        return config.figure_path

    labels = [label for label, _ in labeled_summaries]
    summaries = [summary for _, summary in labeled_summaries]
    positions = np.arange(len(labels))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    add_metric_subplot(
        axes[0],
        positions,
        labels,
        summaries,
        "test_accuracy_mean",
        "test_accuracy",
        "Test-Accuracy",
    )
    add_metric_subplot(
        axes[1],
        positions,
        labels,
        summaries,
        "test_f1_macro_mean",
        "test_f1_macro",
        "Test Macro-F1",
    )
    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#8C8C8C",
                markeredgecolor="black",
                label="Einzelner Seed",
            ),
            Patch(
                facecolor="#B0B0B0",
                edgecolor="black",
                label="Mittelwert",
            ),
        ],
        loc="outside lower center",
        ncol=2,
    )
    fig.suptitle(config.title, fontsize=14)

    config.figure_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, config.figure_path)
    plt.close(fig)
    return config.figure_path


def plot_time_critical_combined() -> Path:
    """Combine both stored time-critical accuracy comparisons."""
    group_specs = (
        (
            "time_critical_strict",
            "Ohne klassenabhängige\nSignalhinweise",
        ),
        (
            "time_critical_weak_signal_cues",
            "Mit schwachen\nSignalhinweisen",
        ),
    )
    model_specs = (
        ("lstm", "LSTM", "#4664AA"),
        ("cfc_autoncp", "CfC-AutoNCP", "#8CB63C"),
    )
    group_centers = np.array([0.0, 1.4])
    model_offsets = np.array([-0.20, 0.20])
    bar_width = 0.34

    summaries_by_group = []
    for result_set_name, _ in group_specs:
        summaries_by_group.append(
            {
                summary["model_name"]: summary
                for _, summary in load_result_summaries(result_set_name)
            }
        )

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
        fig, ax = plt.subplots(figsize=(15 / 2.54, 8.8 / 2.54))
        for group_index, summaries in enumerate(summaries_by_group):
            for model_index, (model_name, _, color) in enumerate(model_specs):
                summary = summaries[model_name]
                position = group_centers[group_index] + model_offsets[model_index]
                ax.bar(
                    position,
                    float(summary["test_accuracy_mean"]),
                    width=bar_width,
                    color=color,
                    edgecolor="black",
                    linewidth=0.7,
                    zorder=2,
                )
                mean = float(summary["test_accuracy_mean"])
                ax.text(
                    position,
                    0.5 * mean,
                    f"{100 * mean:.1f} %".replace(".", ","),
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="black",
                    zorder=4,
                )
                run_values = [
                    float(run["test_accuracy"])
                    for run in summary["runs"]
                ]
                run_offsets = np.linspace(-0.035, 0.035, len(run_values))
                ax.scatter(
                    position + run_offsets,
                    run_values,
                    s=48,
                    color=color,
                    edgecolor="black",
                    linewidth=0.5,
                    zorder=3,
                    clip_on=False,
                )

        chance_level = 1 / 6
        ax.axhline(
            chance_level,
            color="#666666",
            linestyle="--",
            linewidth=1.0,
            zorder=1,
        )
        ax.text(
            np.mean(group_centers),
            chance_level + 0.035,
            "Zufallsniveau\n(16,7 %)",
            ha="center",
            va="bottom",
            color="#555555",
            linespacing=1.15,
        )
        ax.set_ylabel("Testgenauigkeit in %")
        ax.set_ylim(0.0, 1.0)
        ticks = np.linspace(0.0, 1.0, 6)
        ax.set_yticks(ticks, [f"{value:.0f}" for value in ticks * 100])
        ax.set_xticks(group_centers, [label for _, label in group_specs])
        ax.grid(axis="y", alpha=0.25)

        legend_handles = [
            Patch(
                facecolor=color,
                edgecolor="black",
                label=label,
            )
            for _, label, color in model_specs
        ]
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#8C8C8C",
                markeredgecolor="black",
                markersize=3.5,
                label="Einzelner Trainingslauf",
            )
        )
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.53, 0.01),
            ncol=3,
            frameon=False,
            columnspacing=1.2,
            handlelength=1.5,
        )
        fig.subplots_adjust(left=0.14, right=0.98, bottom=0.29, top=0.96)
        TIME_CRITICAL_COMBINED_PATH.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(TIME_CRITICAL_COMBINED_PATH)
        plt.close(fig)
    return TIME_CRITICAL_COMBINED_PATH


def plot_frequency_irregular_combined() -> Path:
    """Combine both stored irregular frequency-model comparisons."""
    group_specs = (
        ("sine_frequency_strong_irregular", "Stark unregelmäßig"),
        ("sine_frequency_extreme_irregular", "Extrem unregelmäßig"),
    )
    model_specs = (
        ("lstm", "LSTM", "#4664AA"),
        ("cfc", "CfC", "#009682"),
        ("cfc_autoncp", "CfC-AutoNCP", "#8CB63C"),
        ("ltc", "LTC", "#A3107C"),
    )
    group_centers = np.array([0.0, 1.4])
    model_offsets = np.array([-0.30, -0.10, 0.10, 0.30])
    bar_width = 0.18

    summaries_by_group = []
    for result_set_name, _ in group_specs:
        summaries_by_group.append(
            {
                summary["model_name"]: summary
                for _, summary in load_result_summaries(result_set_name)
            }
        )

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
        fig, ax = plt.subplots(figsize=(15 / 2.54, 8.3 / 2.54))
        for group_index, summaries in enumerate(summaries_by_group):
            for model_index, (model_name, _, color) in enumerate(model_specs):
                summary = summaries[model_name]
                position = group_centers[group_index] + model_offsets[model_index]
                ax.bar(
                    position,
                    float(summary["test_f1_macro_mean"]),
                    width=bar_width,
                    color=color,
                    edgecolor="black",
                    linewidth=0.7,
                    zorder=2,
                )
                mean = float(summary["test_f1_macro_mean"])
                ax.text(
                    position,
                    0.5 * mean,
                    f"{100 * mean:.1f} %".replace(".", ","),
                    ha="center",
                    va="center",
                    rotation=90,
                    fontsize=8,
                    color="black",
                    zorder=4,
                )
                seed_values = [
                    float(run["test_f1_macro"])
                    for run in summary["runs"]
                ]
                seed_offsets = np.linspace(-0.02, 0.02, len(seed_values))
                ax.scatter(
                    position + seed_offsets,
                    seed_values,
                    s=36,
                    color=color,
                    edgecolor="black",
                    linewidth=0.5,
                    zorder=3,
                    clip_on=False,
                )

        ax.set_ylabel("Test-Macro-F1 in %")
        ax.set_ylim(0.0, 1.0)
        ticks = np.linspace(0.0, 1.0, 6)
        ax.set_yticks(ticks, [f"{value:.0f}" for value in ticks * 100])
        ax.set_xticks(group_centers, [label for _, label in group_specs])
        ax.grid(axis="y", alpha=0.25)

        fig.legend(
            handles=[
                Patch(
                    facecolor=color,
                    edgecolor="black",
                    label=label,
                )
                for _, label, color in model_specs
            ],
            loc="lower center",
            bbox_to_anchor=(0.53, 0.015),
            ncol=4,
            frameon=False,
            columnspacing=1.0,
            handlelength=1.4,
        )
        fig.subplots_adjust(left=0.12, right=0.98, bottom=0.25, top=0.96)
        FREQUENCY_IRREGULAR_COMBINED_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        fig.savefig(FREQUENCY_IRREGULAR_COMBINED_PATH)
        plt.close(fig)
    return FREQUENCY_IRREGULAR_COMBINED_PATH


def plot_sampling_regime_comparison() -> Path:
    """Combine the three fixed-duration sampling regimes in two panels."""
    grouped_results = []
    expected_labels = ["LSTM", "CfC", "CfC AutoNCP", "LTC"]
    for result_set_name, group_label in SAMPLING_COMPARISON_RESULT_SETS:
        labeled_summaries = load_result_summaries(result_set_name)
        if not labeled_summaries:
            raise RuntimeError(f"No summaries found for result set: {result_set_name}")
        summaries_by_label = dict(labeled_summaries)
        labels = list(summaries_by_label)
        if set(labels) != set(expected_labels):
            raise RuntimeError(
                f"Model mismatch for {result_set_name}: {labels} != "
                f"{expected_labels}"
            )
        labeled_summaries = [
            (label, summaries_by_label[label]) for label in expected_labels
        ]
        grouped_results.append((group_label, labeled_summaries))

    model_count = len(expected_labels)
    model_positions = np.arange(model_count, dtype=float)
    bar_width = 0.24
    regime_offsets = (-bar_width, 0.0, bar_width)
    regime_hatches = ("", "///", "xxx")

    def add_combined_metric(
        axis: plt.Axes,
        mean_key: str,
        run_value_key: str,
    ) -> None:
        for regime_index, (_, labeled_summaries) in enumerate(grouped_results):
            offset = regime_offsets[regime_index]
            hatch = regime_hatches[regime_index]
            for model_index, (label, summary) in enumerate(labeled_summaries):
                position = model_positions[model_index] + offset
                mean = float(summary[mean_key])
                color = MODEL_COLORS[label]
                axis.bar(
                    position,
                    mean,
                    width=bar_width * 0.92,
                    color=color,
                    edgecolor="black",
                    linewidth=0.65,
                    hatch=hatch,
                    zorder=2,
                )
                seed_values = [
                    float(run[run_value_key]) for run in summary["runs"]
                ]
                seed_offsets = np.linspace(-0.035, 0.035, len(seed_values))
                axis.scatter(
                    position + seed_offsets,
                    seed_values,
                    s=14,
                    color=color,
                    edgecolor="black",
                    linewidth=0.4,
                    zorder=3,
                    clip_on=False,
                )
                axis.text(
                    position,
                    0.5 * mean,
                    f"{100 * mean:.1f} %".replace(".", ","),
                    ha="center",
                    va="center",
                    rotation=90,
                    fontsize=8,
                    color="white",
                    zorder=4,
                )
        axis.set_ylim(0, 1.0)
        ticks = np.linspace(0.0, 1.0, 6)
        axis.set_yticks(ticks, [f"{value:.0f}" for value in ticks * 100])
        axis.set_ylabel("Test-Macro-F1 in %")
        axis.set_xticks(
            model_positions,
            [
                label.replace("CfC AutoNCP", "CfC-\nAutoNCP")
                for label in expected_labels
            ],
        )
        for tick_label in axis.get_xticklabels():
            tick_label.set_linespacing(0.8)
        axis.grid(True, axis="y", alpha=0.25)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral"],
            "font.size": 12,
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
        }
    )
    fig, axis = plt.subplots(figsize=(15 / 2.54, 9.2 / 2.54))
    add_combined_metric(
        axis, "test_f1_macro_mean", "test_f1_macro"
    )

    fig.legend(
        handles=[
            Patch(
                facecolor="white",
                edgecolor="black",
                hatch=hatch,
                label=label,
            )
            for hatch, (_, label) in zip(regime_hatches, SAMPLING_COMPARISON_RESULT_SETS)
        ]
        + [
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markersize=3.5,
                markerfacecolor="#8C8C8C",
                markeredgecolor="black",
                label="Einzelner Seed",
            ),
            Patch(
                facecolor="#B0B0B0",
                edgecolor="black",
                label="Mittelwert",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=2,
        frameon=False,
        columnspacing=1.0,
        handletextpad=0.45,
    )
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.35, top=0.91)

    SAMPLING_COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(SAMPLING_COMPARISON_PATH)
    plt.close(fig)
    return SAMPLING_COMPARISON_PATH


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create the Accuracy and Macro-F1 model comparison."
    )
    parser.add_argument(
        "result_set",
        choices=(
            *RESULT_SETS,
            "sampling_regimes_3s",
            "time_critical_combined",
            "frequency_irregular_combined",
        ),
        help="Select which stored experiment results should be plotted.",
    )
    return parser.parse_args()


def main() -> None:
    result_set = parse_args().result_set
    output_path = (
        plot_sampling_regime_comparison()
        if result_set == "sampling_regimes_3s"
        else (
            plot_time_critical_combined()
            if result_set == "time_critical_combined"
            else (
                plot_frequency_irregular_combined()
                if result_set == "frequency_irregular_combined"
                else plot_model_comparison(result_set)
            )
        )
    )
    print(f"Saved model comparison to: {output_path}")


if __name__ == "__main__":
    main()
