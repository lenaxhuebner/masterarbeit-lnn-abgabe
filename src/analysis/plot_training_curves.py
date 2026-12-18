"""Plot training and validation curves for one stored experiment seed."""

from pathlib import Path
import argparse
import csv
import json
import os

import matplotlib

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib").resolve()))
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.analysis.result_sets import RESULT_SETS
from src.visualization.common import save_figure


DEFAULT_MODELS = ("ltc", "cfc", "cfc_autoncp", "lstm")
LOSS_CURVE_MODELS = ("lstm", "cfc", "cfc_autoncp", "ltc")
MODEL_LABELS = {
    "ltc": "LTC",
    "cfc": "CfC",
    "cfc_autoncp": "CfC-AutoNCP",
    "lstm": "LSTM",
}
MODEL_COLORS = {
    "lstm": "#4664AA",
    "cfc": "#009682",
    "cfc_autoncp": "#8CB63C",
    "ltc": "#A3107C",
}
TRAIN_COLOR = "#0072B2"
VALIDATION_COLOR = "#D55E00"


def latest_histories_by_seed(model_dir: Path) -> dict[int, Path]:
    """Return the latest complete history indexed by seed."""
    histories: dict[int, tuple[str, Path]] = {}
    for summary_path in model_dir.glob("*_summary.json"):
        with summary_path.open(encoding="utf-8") as file:
            summary = json.load(file)
        if "seed" not in summary or "run_id" not in summary:
            continue

        run_id = str(summary["run_id"])
        history_path = model_dir / f"{run_id}_history.csv"
        if not history_path.exists():
            continue

        seed = int(summary["seed"])
        if seed not in histories or run_id > histories[seed][0]:
            histories[seed] = (run_id, history_path)

    return {seed: histories[seed][1] for seed in sorted(histories)}


def read_history(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"History is empty: {path}")

    columns = ("epoch", "train_loss", "val_loss", "train_accuracy", "val_accuracy")
    return {
        column: np.asarray([float(row[column]) for row in rows], dtype=float)
        for column in columns
    }


def plot_metric(
    ax: plt.Axes,
    history: dict[str, np.ndarray],
    metric: str,
    color: str | None = None,
) -> None:
    train_key = f"train_{metric}"
    validation_key = f"val_{metric}"

    for key, label, default_color, linestyle in (
        (train_key, "Training", TRAIN_COLOR, "-"),
        (validation_key, "Validation", VALIDATION_COLOR, "--"),
    ):
        ax.plot(
            history["epoch"],
            history[key],
            color=color or default_color,
            linestyle=linestyle,
            linewidth=1.8,
            label=label,
        )

    ax.set_xlabel("Epoche")
    ax.grid(alpha=0.25)
    if metric == "loss":
        ax.set_ylabel("Loss")
        ax.set_ylim(0.0, 2.3)
    else:
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0.0, 1.0)


def training_curve_path(result_set_name: str) -> Path:
    comparison_path = RESULT_SETS[result_set_name].figure_path
    filename = comparison_path.name.replace("model_comparison", "training_curves")
    return comparison_path.with_name(filename)


def loss_curve_path(result_set_name: str) -> Path:
    comparison_path = RESULT_SETS[result_set_name].figure_path
    filename = comparison_path.name.replace("model_comparison", "loss_curves")
    return comparison_path.with_name(filename)


def result_histories_by_seed(config, model_name: str) -> dict[int, Path]:
    """Merge histories from all configured run dirs; later dirs take priority."""
    histories: dict[int, Path] = {}
    for run_dir in (config.run_dir, *config.additional_run_dirs):
        histories.update(latest_histories_by_seed(run_dir / model_name))
    return histories


def plot_training_curves(
    result_set_name: str,
    models: tuple[str, ...] = DEFAULT_MODELS,
    seed: int = 1,
) -> Path:
    config = RESULT_SETS[result_set_name]
    if config.run_dir is None:
        raise ValueError(f"Result set has no run directory: {result_set_name}")

    available_models = [
        model_name
        for model_name in models
        if seed in result_histories_by_seed(config, model_name)
    ]
    if not available_models:
        raise RuntimeError(f"No training histories found for: {result_set_name}")

    fig, axes = plt.subplots(
        len(available_models),
        2,
        figsize=(13, 3.3 * len(available_models)),
        squeeze=False,
        constrained_layout=True,
    )

    for row, model_name in enumerate(available_models):
        history_path = result_histories_by_seed(config, model_name)[seed]
        history = read_history(history_path)

        loss_ax, accuracy_ax = axes[row]
        plot_metric(loss_ax, history, "loss")
        plot_metric(accuracy_ax, history, "accuracy")
        loss_ax.set_title(f"{MODEL_LABELS[model_name]}: Loss")
        accuracy_ax.set_title(f"{MODEL_LABELS[model_name]}: Accuracy")

        if row == 0:
            loss_ax.legend(loc="best")
            accuracy_ax.legend(loc="best")

    fig.suptitle(
        config.title + f"\nTrainings- und Validierungskurven (Seed {seed})",
        fontsize=14,
    )
    output_path = training_curve_path(result_set_name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_loss_curves(
    result_set_name: str,
    models: tuple[str, ...] = DEFAULT_MODELS,
    seed: int = 1,
) -> Path:
    """Plot only training and validation loss with shared axis limits."""
    config = RESULT_SETS[result_set_name]
    if config.run_dir is None:
        raise ValueError(f"Result set has no run directory: {result_set_name}")

    histories = {}
    model_order = [name for name in LOSS_CURVE_MODELS if name in models]
    model_order.extend(name for name in models if name not in model_order)
    for model_name in model_order:
        paths_by_seed = result_histories_by_seed(config, model_name)
        if seed in paths_by_seed:
            histories[model_name] = read_history(paths_by_seed[seed])
    if not histories:
        raise RuntimeError(f"No training histories found for: {result_set_name}")

    max_epoch = max(float(history["epoch"][-1]) for history in histories.values())
    rows = int(np.ceil(len(histories) / 2))
    fig, axes = plt.subplots(
        rows,
        2,
        figsize=(12, 3.6 * rows),
        sharex=True,
        sharey=True,
        squeeze=False,
        constrained_layout=True,
    )

    for ax, (model_name, history) in zip(axes.flat, histories.items()):
        plot_metric(ax, history, "loss", color=MODEL_COLORS[model_name])
        ax.set_xlim(1, max_epoch)
        ax.set_title(MODEL_LABELS[model_name])

    for ax in axes.flat[len(histories):]:
        ax.set_visible(False)

    output_path = loss_curve_path(result_set_name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, output_path)
    plt.close(fig)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_set", choices=RESULT_SETS)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_LABELS,
        default=list(DEFAULT_MODELS),
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--loss-only",
        action="store_true",
        help="Plot only the training and validation loss.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plot_function = plot_loss_curves if args.loss_only else plot_training_curves
    output_path = plot_function(args.result_set, tuple(args.models), seed=args.seed)
    print(f"Saved training curves to: {output_path}")


if __name__ == "__main__":
    main()
