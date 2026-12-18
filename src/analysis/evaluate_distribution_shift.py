"""Evaluate stored checkpoints on a separate external test dataset."""

from pathlib import Path
from src.visualization.common import save_figure
import argparse
import csv
from dataclasses import dataclass
import json
import os

import matplotlib

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib").resolve()))
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.analysis.plot_confusion_matrices import find_checkpoint, make_model
from src.analysis.result_sets import load_result_summaries
from src.data.toy.dataset import ToyHARDataset
from src.training import evaluate


MODEL_NAMES = ("lstm", "cfc_autoncp")
MODEL_LABELS = {
    "cfc_autoncp": "CfC-AutoNCP",
    "lstm": "LSTM",
}
MODEL_COLORS = {
    "lstm": "#4664AA",
    "cfc_autoncp": "#8CB63C",
}
COMBINED_FIGURE_PATH = Path(
    "figures/toy/fixed_duration_3s/results/distribution_shift/"
    "generalization_irregular_strong_combined.pdf"
)


@dataclass(frozen=True)
class ShiftExperiment:
    experiment_name: str
    source_result_set: str
    source_dataset_path: Path
    external_test_dataset_path: Path
    output_dir: Path
    figure_path: Path
    source_test_label: str
    external_test_label: str
    figure_title: str


EXPERIMENTS = {
    "irregular-to-strong": ShiftExperiment(
        experiment_name="irregular_train_validation_to_strong_irregular_test",
        source_result_set=(
            "irregular_3s_variable_noise0p3_parameter_budget_20k_"
            "train100pct_200epochs"
        ),
        source_dataset_path=Path(
            "data/processed/toy/toy_dataset_irregular_3s_variable_noise0p3.npz"
        ),
        external_test_dataset_path=Path(
            "data/processed/toy/toy_dataset_strong_irregular_3s_variable_noise0p3.npz"
        ),
        output_dir=Path(
            "results/toy/distribution_shift/"
            "irregular_to_strong_irregular_3s_variable_noise0p3"
        ),
        figure_path=Path(
            "figures/toy/fixed_duration_3s/results/distribution_shift/"
            "irregular_to_strong_irregular_3s_variable_noise0p3/"
            "generalization_irregular_to_strong.pdf"
        ),
        source_test_label="Irregulaerer Testsplit",
        external_test_label="Externer stark irregulaerer Testdatensatz",
        figure_title=(
            "Verteilungsverschiebung: Training/Validation irregulaer, "
            "Test stark irregulaer"
        ),
    ),
    "strong-to-irregular": ShiftExperiment(
        experiment_name="strong_irregular_train_validation_to_irregular_test",
        source_result_set=(
            "strong_irregular_3s_variable_noise0p3_parameter_budget_20k_"
            "train100pct_200epochs"
        ),
        source_dataset_path=Path(
            "data/processed/toy/toy_dataset_strong_irregular_3s_variable_noise0p3.npz"
        ),
        external_test_dataset_path=Path(
            "data/processed/toy/toy_dataset_irregular_3s_variable_noise0p3.npz"
        ),
        output_dir=Path(
            "results/toy/distribution_shift/"
            "strong_irregular_to_irregular_3s_variable_noise0p3"
        ),
        figure_path=Path(
            "figures/toy/fixed_duration_3s/results/distribution_shift/"
            "strong_irregular_to_irregular_3s_variable_noise0p3/"
            "generalization_strong_to_irregular.pdf"
        ),
        source_test_label="Stark irregulaerer Testsplit",
        external_test_label="Externer irregulaerer Testdatensatz",
        figure_title=(
            "Verteilungsverschiebung: Training/Validation stark irregulaer, "
            "Test irregulaer"
        ),
    ),
}


def validate_datasets(config: ShiftExperiment) -> None:
    source = ToyHARDataset(config.source_dataset_path)
    external = ToyHARDataset(config.external_test_dataset_path)
    if not np.array_equal(source.channel_names, external.channel_names):
        raise ValueError("Source and external test channels do not match")
    if set(np.unique(source.labels)) != set(np.unique(external.labels)):
        raise ValueError("Source and external test classes do not match")


def evaluate_external_test(config: ShiftExperiment) -> dict[str, object]:
    validate_datasets(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loss_fn = nn.CrossEntropyLoss()
    external_dataset = ToyHARDataset(config.external_test_dataset_path)
    external_loader = DataLoader(external_dataset, batch_size=32)

    summaries = {
        summary["model_name"]: summary
        for _, summary in load_result_summaries(config.source_result_set)
        if summary["model_name"] in MODEL_NAMES
    }
    missing_models = set(MODEL_NAMES) - set(summaries)
    if missing_models:
        raise RuntimeError(
            "Missing source summaries for: " + ", ".join(sorted(missing_models))
        )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    model_results: dict[str, object] = {}
    for model_name in MODEL_NAMES:
        rows = []
        for run in sorted(summaries[model_name]["runs"], key=lambda item: item["seed"]):
            if Path(run["dataset_path"]) != config.source_dataset_path:
                raise ValueError(
                    f"Unexpected training dataset for {run['run_id']}: "
                    f"{run['dataset_path']}"
                )

            model = make_model(run).to(device)
            state_dict = torch.load(find_checkpoint(run), map_location=device)
            model.load_state_dict(state_dict)
            external_metrics = evaluate(
                model,
                external_loader,
                loss_fn,
                device,
            )
            row = {
                "seed": int(run["seed"]),
                "checkpoint_path": str(find_checkpoint(run)),
                "source_test_accuracy": float(run["test_accuracy"]),
                "source_test_f1_macro": float(run["test_f1_macro"]),
                "source_test_loss": float(run["test_loss"]),
                "external_test_accuracy": external_metrics["accuracy"],
                "external_test_f1_macro": external_metrics["f1_macro"],
                "external_test_loss": external_metrics["loss"],
            }
            row["accuracy_change"] = (
                row["external_test_accuracy"] - row["source_test_accuracy"]
            )
            row["f1_macro_change"] = (
                row["external_test_f1_macro"] - row["source_test_f1_macro"]
            )
            rows.append(row)
            print(
                f"{MODEL_LABELS[model_name]} seed {row['seed']} | "
                f"external acc {row['external_test_accuracy']:.3f}, "
                f"external f1 {row['external_test_f1_macro']:.3f}"
            )

        aggregate: dict[str, object] = {
            "model_name": model_name,
            "label": MODEL_LABELS[model_name],
            "runs": rows,
        }
        for metric in (
            "source_test_accuracy",
            "source_test_f1_macro",
            "source_test_loss",
            "external_test_accuracy",
            "external_test_f1_macro",
            "external_test_loss",
            "accuracy_change",
            "f1_macro_change",
        ):
            values = np.asarray([row[metric] for row in rows], dtype=float)
            aggregate[f"{metric}_mean"] = float(values.mean())
            aggregate[f"{metric}_std"] = float(
                values.std(ddof=1 if len(values) > 1 else 0)
            )

        csv_path = config.output_dir / f"{model_name}_external_test_runs.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        model_results[model_name] = aggregate

    result = {
        "experiment": config.experiment_name,
        "source_result_set": config.source_result_set,
        "source_dataset_path": str(config.source_dataset_path),
        "source_split_protocol": (
            "Existing 70% training and 15% validation splits; the source "
            "15% test split is reported only as the in-distribution reference."
        ),
        "external_test_dataset_path": str(config.external_test_dataset_path),
        "external_test_size": len(external_dataset),
        "external_test_protocol": "All samples are used only for testing.",
        "models": model_results,
    }
    summary_path = config.output_dir / "distribution_shift_summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    save_comparison_plot(result, config)
    return result


def save_comparison_plot(
    result: dict[str, object],
    config: ShiftExperiment,
) -> Path:
    model_results = result["models"]
    x = np.arange(len(MODEL_NAMES))
    width = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), constrained_layout=True)

    for ax, metric, title in (
        (axes[0], "accuracy", "Accuracy"),
        (axes[1], "f1_macro", "Macro-F1"),
    ):
        source_means = [
            model_results[name][f"source_test_{metric}_mean"]
            for name in MODEL_NAMES
        ]
        external_means = [
            model_results[name][f"external_test_{metric}_mean"]
            for name in MODEL_NAMES
        ]

        ax.bar(
            x - width / 2,
            source_means,
            width,
            label=config.source_test_label,
            color="#0072B2",
        )
        ax.bar(
            x + width / 2,
            external_means,
            width,
            label=config.external_test_label,
            color="#D55E00",
        )

        for model_index, model_name in enumerate(MODEL_NAMES):
            runs = model_results[model_name]["runs"]
            offsets = np.linspace(-0.045, 0.045, len(runs))
            source_values = [run[f"source_test_{metric}"] for run in runs]
            external_values = [run[f"external_test_{metric}"] for run in runs]
            ax.scatter(
                model_index - width / 2 + offsets,
                source_values,
                s=42,
                color="#0072B2",
                edgecolor="black",
                linewidth=0.5,
                zorder=3,
            )
            ax.scatter(
                model_index + width / 2 + offsets,
                external_values,
                s=42,
                color="#D55E00",
                edgecolor="black",
                linewidth=0.5,
                zorder=3,
            )
        ax.set_xticks(x, [MODEL_LABELS[name] for name in MODEL_NAMES])
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#8C8C8C",
            markeredgecolor="black",
            label="Einzelner Seed",
        )
    )
    axes[0].legend(handles=handles, labels=labels + ["Einzelner Seed"], loc="lower left")
    fig.suptitle(config.figure_title, fontsize=13)
    config.figure_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, config.figure_path)
    plt.close(fig)
    return config.figure_path


def load_stored_result(config: ShiftExperiment) -> dict[str, object]:
    """Load an existing distribution-shift summary without reevaluating models."""
    summary_path = config.output_dir / "distribution_shift_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Stored result not found: {summary_path}")
    with summary_path.open(encoding="utf-8") as file:
        return json.load(file)


def plot_combined_generalization() -> Path:
    """Combine both stored sampling-shift directions in one Macro-F1 figure."""
    panel_specs = (
        (
            load_stored_result(EXPERIMENTS["irregular-to-strong"]),
            "Training bei\nunregelmäßiger Abtastung",
        ),
        (
            load_stored_result(EXPERIMENTS["strong-to-irregular"]),
            "Training bei stark\nunregelmäßiger Abtastung",
        ),
    )
    x = np.arange(len(MODEL_NAMES), dtype=float)
    width = 0.30

    with plt.rc_context(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral"],
            "font.size": 12,
            "mathtext.fontset": "cm",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
        }
    ):
        fig, axes = plt.subplots(
            1,
            2,
            figsize=(15 / 2.54, 8.3 / 2.54),
            sharey=True,
        )
        for panel_index, (ax, (result, title)) in enumerate(zip(axes, panel_specs)):
            model_results = result["models"]
            for model_index, model_name in enumerate(MODEL_NAMES):
                model_result = model_results[model_name]
                color = MODEL_COLORS[model_name]
                runs = model_result["runs"]
                seed_offsets = np.linspace(-0.035, 0.035, len(runs))
                for condition_index, (mean_key, value_key, hatch) in enumerate(
                    (
                        ("source_test_f1_macro_mean", "source_test_f1_macro", ""),
                        ("external_test_f1_macro_mean", "external_test_f1_macro", "///"),
                    )
                ):
                    position = x[model_index] + (condition_index - 0.5) * width
                    ax.bar(
                        position,
                        model_result[mean_key],
                        width=width,
                        color=color,
                        edgecolor="black",
                        linewidth=0.65,
                        hatch=hatch,
                        zorder=2,
                    )
                    mean = float(model_result[mean_key])
                    ax.text(
                        position,
                        0.5 * mean,
                        f"{100 * mean:.1f} %".replace(".", ","),
                        ha="center",
                        va="center",
                        fontsize=9,
                        color="white",
                        zorder=4,
                    )
                    ax.scatter(
                        position + seed_offsets,
                        [run[value_key] for run in runs],
                        s=14,
                        color=color,
                        edgecolor="black",
                        linewidth=0.4,
                        zorder=3,
                    )

            ax.set_title(title, linespacing=0.9)
            ax.set_xticks(x, [MODEL_LABELS[name] for name in MODEL_NAMES])
            ax.set_ylim(0.0, 1.0)
            ticks = np.linspace(0.0, 1.0, 6)
            ax.set_yticks(ticks, [f"{value:.0f}" for value in ticks * 100])
            ax.grid(axis="y", alpha=0.25)
            ax.tick_params(axis="y", labelleft=(panel_index == 0))
        axes[0].set_ylabel("Test-Macro-F1 in %")

        legend_handles = [
            Patch(
                facecolor="#B0B0B0",
                edgecolor="black",
                label="Gleiche Abtastbedingung",
            ),
            Patch(
                facecolor="#B0B0B0",
                edgecolor="black",
                hatch="///",
                label="Andere Abtastbedingung",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#8C8C8C",
                markeredgecolor="black",
                markersize=3.5,
                label="Einzelner Seed",
            ),
        ]
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.01),
            ncol=2,
            frameon=False,
            columnspacing=1.2,
            handlelength=1.5,
        )
        fig.subplots_adjust(left=0.13, right=0.985, bottom=0.29, top=0.82, wspace=0.16)
        COMBINED_FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(COMBINED_FIGURE_PATH)
        plt.close(fig)
    return COMBINED_FIGURE_PATH


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate checkpoints under a changed sampling distribution."
    )
    parser.add_argument(
        "direction",
        choices=(*EXPERIMENTS, "combined"),
        nargs="?",
        default="irregular-to-strong",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.direction == "combined":
        print(f"Combined plot saved to: {plot_combined_generalization()}")
        return
    config = EXPERIMENTS[args.direction]
    result = evaluate_external_test(config)
    print(
        "Summary saved to: "
        f"{config.output_dir / 'distribution_shift_summary.json'}"
    )
    print(f"Comparison plot saved to: {config.figure_path}")
    for model_name in MODEL_NAMES:
        model_result = result["models"][model_name]
        print(
            f"{MODEL_LABELS[model_name]} | external accuracy "
            f"{model_result['external_test_accuracy_mean']:.3f} +/- "
            f"{model_result['external_test_accuracy_std']:.3f}, external F1 "
            f"{model_result['external_test_f1_macro_mean']:.3f} +/- "
            f"{model_result['external_test_f1_macro_std']:.3f}"
        )


if __name__ == "__main__":
    main()
