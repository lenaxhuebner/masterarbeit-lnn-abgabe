"""Create thesis-ready comparison figures for the final EHUNAM models."""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "lnn_har_matplotlib"),
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


COLORS = {"LSTM": "#2878B5", "CfC": "#D9534F"}
SUBJECTS = tuple("abcdefg")
ACTIVITIES = ("W", "S", "J", "T", "G", "F")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _discover_summaries(root: Path) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*_summary.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if (
            isinstance(value, dict)
            and isinstance(value.get("seed"), int)
            and value.get("run_id")
        ):
            value["_summary_path"] = str(path)
            summaries.append(value)
    if not summaries:
        raise FileNotFoundError(f"No single-seed summaries below {root}")
    return summaries


def _save(figure: plt.Figure, output_dir: Path, name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def _percent_axis(axis: plt.Axes) -> None:
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)


def plot_subject_f1(
    summaries: dict[str, list[dict[str, Any]]], output_dir: Path
) -> None:
    x = np.arange(len(SUBJECTS))
    width = 0.36
    figure, axis = plt.subplots(figsize=(8.3, 4.8))
    for offset, model in ((-width / 2, "LSTM"), (width / 2, "CfC")):
        grouped: dict[str, list[float]] = defaultdict(list)
        for run in summaries[model]:
            subject = str(run["dataset_metadata"]["outer_test_subject"])
            grouped[subject].append(float(run["test_f1_macro"]))
        means = np.asarray([np.mean(grouped[value]) for value in SUBJECTS])
        stds = np.asarray([np.std(grouped[value]) for value in SUBJECTS])
        axis.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=model,
            color=COLORS[model],
            edgecolor="black",
            linewidth=0.4,
        )
    axis.set(
        xticks=x,
        xticklabels=[value.upper() for value in SUBJECTS],
        xlabel="Zurückgehaltene Testperson",
        ylabel="Test-Macro-F1",
        title="LOSO-Ergebnis je Testperson (Mittelwert ± Standardabweichung)",
        ylim=(0.25, 0.75),
    )
    _percent_axis(axis)
    axis.legend()
    _save(figure, output_dir, "01_test_f1_by_subject")


def plot_class_f1(confusion_root: Path, output_dir: Path) -> None:
    paths = {
        "LSTM": confusion_root
        / "final_mlp_lstm/overall/test_per_class_metrics.csv",
        "CfC": confusion_root
        / "final_mlp_cfc/overall/test_per_class_metrics.csv",
    }
    x = np.arange(len(ACTIVITIES))
    width = 0.36
    figure, axis = plt.subplots(figsize=(7.8, 4.8))
    for offset, model in ((-width / 2, "LSTM"), (width / 2, "CfC")):
        rows = _read_csv(paths[model])
        values = [float(row["f1"]) for row in rows]
        axis.bar(
            x + offset,
            values,
            width,
            label=model,
            color=COLORS[model],
            edgecolor="black",
            linewidth=0.4,
        )
    axis.set(
        xticks=x,
        xticklabels=ACTIVITIES,
        xlabel="Aktivitätsklasse",
        ylabel="F1-Score",
        title="Klassenbezogener F1-Score im aggregierten LOSO-Test",
        ylim=(0.0, 0.85),
    )
    _percent_axis(axis)
    axis.legend()
    _save(figure, output_dir, "02_per_class_f1")


def _read_matrix(path: Path) -> np.ndarray:
    rows = _read_csv(path)
    return np.asarray(
        [[float(row[name]) for name in ACTIVITIES] for row in rows],
        dtype=np.float64,
    )


def plot_confusion_difference(confusion_root: Path, output_dir: Path) -> None:
    lstm = _read_matrix(
        confusion_root
        / "final_mlp_lstm/overall/test_confusion_normalized.csv"
    )
    cfc = _read_matrix(
        confusion_root / "final_mlp_cfc/overall/test_confusion_normalized.csv"
    )
    difference = lstm - cfc
    limit = float(np.ceil(np.max(np.abs(difference)) * 100.0) / 100.0)
    figure, axis = plt.subplots(figsize=(7.0, 5.5))
    image = axis.imshow(
        difference,
        cmap="RdBu",
        vmin=-limit,
        vmax=limit,
    )
    figure.colorbar(
        image,
        ax=axis,
        label="Differenz LSTM − CfC in Prozentpunkten",
        format=lambda value, _: f"{value * 100:.0f}",
    )
    axis.set(
        xticks=np.arange(len(ACTIVITIES)),
        yticks=np.arange(len(ACTIVITIES)),
        xticklabels=ACTIVITIES,
        yticklabels=ACTIVITIES,
        xlabel="Vorhergesagte Aktivität",
        ylabel="Wahre Aktivität",
        title="Differenz der normalisierten Confusion Matrices",
    )
    for row in range(difference.shape[0]):
        for column in range(difference.shape[1]):
            value = difference[row, column]
            axis.text(
                column,
                row,
                f"{value * 100:+.1f}",
                ha="center",
                va="center",
                color="white" if abs(value) > 0.55 * limit else "black",
                fontsize=8,
            )
    _save(figure, output_dir, "03_confusion_difference_lstm_minus_cfc")


def plot_split_f1(
    summaries: dict[str, list[dict[str, Any]]], output_dir: Path
) -> None:
    fields = (
        ("Training", "best_checkpoint_train_f1_macro"),
        ("Validation", "validation_f1_macro_at_selected_checkpoint"),
        ("Test", "test_f1_macro"),
    )
    x = np.arange(len(fields))
    width = 0.36
    figure, axis = plt.subplots(figsize=(7.3, 4.8))
    for offset, model in ((-width / 2, "LSTM"), (width / 2, "CfC")):
        values = [
            np.asarray([float(run[field]) for run in summaries[model]])
            for _, field in fields
        ]
        axis.bar(
            x + offset,
            [float(np.mean(value)) for value in values],
            width,
            yerr=[float(np.std(value)) for value in values],
            capsize=4,
            label=model,
            color=COLORS[model],
            edgecolor="black",
            linewidth=0.4,
        )
    axis.set(
        xticks=x,
        xticklabels=[label for label, _ in fields],
        ylabel="Macro-F1 am ausgewählten Checkpoint",
        title="Training, Validation und LOSO-Test",
        ylim=(0.25, 0.9),
    )
    _percent_axis(axis)
    axis.legend()
    _save(figure, output_dir, "04_train_validation_test_f1")


def plot_runtime_performance(
    summaries: dict[str, list[dict[str, Any]]], output_dir: Path
) -> None:
    figure, axis = plt.subplots(figsize=(7.1, 4.8))
    for model in ("LSTM", "CfC"):
        runs = summaries[model]
        hours = np.asarray(
            [float(run["training_elapsed_seconds"]) / 3600.0 for run in runs]
        )
        scores = np.asarray([float(run["test_f1_macro"]) for run in runs])
        parameters = int(runs[0]["trainable_parameters"])
        axis.errorbar(
            float(np.mean(hours)),
            float(np.mean(scores)),
            xerr=float(np.std(hours)),
            yerr=float(np.std(scores)),
            fmt="o",
            markersize=10,
            capsize=4,
            color=COLORS[model],
            markeredgecolor="black",
            label=model,
        )
        axis.annotate(
            f"{model}\n{parameters:,} Parameter".replace(",", "."),
            (float(np.mean(hours)), float(np.mean(scores))),
            xytext=(9, 8 if model == "LSTM" else -38),
            textcoords="offset points",
        )
    axis.set_xscale("log")
    axis.set(
        xlabel="Mittlere Trainingsdauer pro Lauf in Stunden (logarithmisch)",
        ylabel="Test-Macro-F1",
        title="Leistung und Trainingsaufwand",
        ylim=(0.42, 0.66),
    )
    _percent_axis(axis)
    axis.grid(axis="x", alpha=0.25, which="both")
    axis.legend()
    _save(figure, output_dir, "05_runtime_performance")


def _history_for_summary(summary: dict[str, Any]) -> list[dict[str, str]]:
    summary_path = Path(summary["_summary_path"])
    history_path = summary_path.with_name(
        summary_path.name.replace("_summary.json", "_history.csv")
    )
    if not history_path.exists():
        raise FileNotFoundError(f"Missing history for {summary_path}")
    return _read_csv(history_path)


def plot_learning_curves(
    summaries: dict[str, list[dict[str, Any]]],
    output_dir: Path,
    epochs: int,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), sharex=True, sharey=True)
    epoch_values = np.arange(1, epochs + 1)
    for axis, model in zip(axes, ("LSTM", "CfC"), strict=True):
        histories = [_history_for_summary(run) for run in summaries[model]]
        if any(len(history) < epochs for history in histories):
            raise ValueError(
                f"At least one {model} run has fewer than {epochs} epochs"
            )
        for field, label, linestyle in (
            ("train_f1_macro", "Training", "-"),
            ("val_f1_macro", "Validation", "--"),
        ):
            matrix = np.asarray(
                [
                    [float(row[field]) for row in history[:epochs]]
                    for history in histories
                ]
            )
            mean = matrix.mean(axis=0)
            std = matrix.std(axis=0)
            axis.plot(
                epoch_values,
                mean,
                color=COLORS[model],
                linestyle=linestyle,
                linewidth=2.0,
                label=label,
            )
            axis.fill_between(
                epoch_values,
                mean - std,
                mean + std,
                color=COLORS[model],
                alpha=0.13,
            )
        median_epoch = float(
            np.median([float(run["best_epoch"]) for run in summaries[model]])
        )
        axis.axvline(
            median_epoch,
            color="black",
            linestyle=":",
            linewidth=1.2,
            label=f"Median ausgewählter Checkpoint ({median_epoch:.0f})",
        )
        axis.set(
            title=model,
            xlabel="Epoche",
            xticks=np.arange(1, epochs + 1, 3),
            xlim=(1, epochs),
            ylim=(0.1, 0.95),
        )
        _percent_axis(axis)
        axis.legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel("Macro-F1")
    figure.suptitle(
        f"Lernkurven der ersten {epochs} Epochen (Mittelwert ± Standardabweichung)"
    )
    _save(figure, output_dir, "06_learning_curves")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lstm-root",
        type=Path,
        default=Path(
            "results/ehunam/runs/"
            "final_mlp_lstm_adaptive_lr_loso_seeds123_logged"
        ),
    )
    parser.add_argument(
        "--cfc-root",
        type=Path,
        default=Path(
            "results/ehunam/runs/final_mlp_cfc_fixed_lr_loso_seeds123"
        ),
    )
    parser.add_argument(
        "--confusion-root",
        type=Path,
        default=Path("figures/ehunam/confusion_matrices"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("figures/ehunam/final_model_comparison"),
    )
    parser.add_argument("--learning-curve-epochs", type=int, default=16)
    args = parser.parse_args()

    if args.learning_curve_epochs <= 0:
        raise ValueError("learning-curve-epochs must be positive")
    summaries = {
        "LSTM": _discover_summaries(args.lstm_root),
        "CfC": _discover_summaries(args.cfc_root),
    }
    for model, runs in summaries.items():
        if len(runs) != 21:
            raise ValueError(f"Expected 21 {model} runs, found {len(runs)}")

    plot_subject_f1(summaries, args.output_dir)
    plot_class_f1(args.confusion_root, args.output_dir)
    plot_confusion_difference(args.confusion_root, args.output_dir)
    plot_split_f1(summaries, args.output_dir)
    plot_runtime_performance(summaries, args.output_dir)
    plot_learning_curves(
        summaries,
        args.output_dir,
        args.learning_curve_epochs,
    )
    print(f"Saved comparison figures to: {args.output_dir}")


if __name__ == "__main__":
    main()
