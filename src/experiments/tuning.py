from pathlib import Path
from collections.abc import Callable
import csv
import json


MultiSeedRunner = Callable[..., dict[str, object]]


def _format_float(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def save_tuning_summary(
    summaries: list[dict[str, object]],
    output_dir: str | Path,
    file_stem: str,
) -> None:
    """Save sorted tuning results as JSON and CSV."""
    # JSON bewahrt die vollständigen verschachtelten Laufdaten; CSV ist für die
    # schnelle Auswertung und den Import in Tabellenprogramme gedacht.
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_json_path = output_dir / f"{file_stem}.json"
    with summary_json_path.open("w", encoding="utf-8") as file:
        json.dump({"runs": summaries}, file, indent=2)

    fieldnames = [
        "rank",
        "model_name",
        "dataset_path",
        "hidden_size",
        "num_layers",
        "activation",
        "learning_rate",
        "seeds",
        "test_accuracy_mean",
        "test_accuracy_std",
        "test_f1_macro_mean",
        "test_f1_macro_std",
        "test_loss_mean",
        "test_loss_std",
        "best_val_accuracy_mean",
        "best_val_accuracy_std",
        "best_val_f1_macro_mean",
        "best_val_f1_macro_std",
        "result_group",
    ]

    summary_csv_path = output_dir / f"{file_stem}.csv"
    with summary_csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for rank, summary in enumerate(summaries, start=1):
            writer.writerow(
                {
                    "rank": rank,
                    "model_name": summary["model_name"],
                    "dataset_path": summary["runs"][0]["dataset_path"],
                    "hidden_size": summary["hidden_size"],
                    "num_layers": summary.get("num_layers", 1),
                    "activation": summary.get("activation", "tanh"),
                    "learning_rate": summary["learning_rate"],
                    "seeds": ",".join(str(seed) for seed in summary["seeds"]),
                    "test_accuracy_mean": summary["test_accuracy_mean"],
                    "test_accuracy_std": summary["test_accuracy_std"],
                    "test_f1_macro_mean": summary.get("test_f1_macro_mean"),
                    "test_f1_macro_std": summary.get("test_f1_macro_std"),
                    "test_loss_mean": summary["test_loss_mean"],
                    "test_loss_std": summary["test_loss_std"],
                    "best_val_accuracy_mean": summary["best_val_accuracy_mean"],
                    "best_val_accuracy_std": summary["best_val_accuracy_std"],
                    "best_val_f1_macro_mean": summary.get(
                        "best_val_f1_macro_mean"
                    ),
                    "best_val_f1_macro_std": summary.get(
                        "best_val_f1_macro_std"
                    ),
                    "result_group": summary["group_id"],
                }
            )

    best = summaries[0]
    print(
        "\nBest setting | "
        f"model={best['model_name']}, "
        f"hidden_size={best['hidden_size']}, "
        f"num_layers={best.get('num_layers', 1)}, "
        f"activation={best.get('activation', 'tanh')}, "
        f"learning_rate={best['learning_rate']}, "
        f"test acc {best['test_accuracy_mean']:.3f} "
        f"+/- {best['test_accuracy_std']:.3f}, "
        f"test f1 {best.get('test_f1_macro_mean', float('nan')):.3f} "
        f"+/- {best.get('test_f1_macro_std', float('nan')):.3f}"
    )
    print(f"Tuning CSV saved to: {summary_csv_path}")
    print(f"Tuning JSON saved to: {summary_json_path}")


def tune_hyperparameters(
    model_name: str,
    hidden_sizes: tuple[int, ...],
    learning_rates: tuple[float, ...],
    num_layers_options: tuple[int, ...] = (1,),
    activations: tuple[str, ...] = ("tanh",),
    dataset_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    seeds: tuple[int, ...] = (1, 2, 3),
    epochs: int = 20,
    batch_size: int = 32,
    file_stem: str | None = None,
    *,
    run_multiple_seeds: MultiSeedRunner,
) -> list[dict[str, object]]:
    """Run a small grid search for any supported model."""
    if dataset_path is None:
        raise ValueError("dataset_path must be provided")
    if output_dir is None:
        raise ValueError("output_dir must be provided")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    file_stem = file_stem or f"{model_name}_tuning_summary"

    # Das Tuning erzeugt lediglich Parameterkombinationen. Jeder eigentliche
    # Trainingslauf wird weiterhin vom übergebenen Multi-Seed-Runner ausgeführt.
    summaries = []
    for hidden_size in hidden_sizes:
        for num_layers in num_layers_options:
            for activation in activations:
                for learning_rate in learning_rates:
                    print(
                        "\nTuning | "
                        f"model={model_name}, "
                        f"hidden_size={hidden_size}, "
                        f"num_layers={num_layers}, "
                        f"activation={activation}, "
                        f"learning_rate={learning_rate}"
                    )
                    run_dir = (
                        output_dir
                        / (
                            f"hidden{hidden_size}_layers{num_layers}_"
                            f"act{activation}_lr{_format_float(learning_rate)}"
                        )
                    )
                    summary = run_multiple_seeds(
                        seeds=seeds,
                        model_name=model_name,
                        dataset_path=dataset_path,
                        results_dir=run_dir,
                        batch_size=batch_size,
                        epochs=epochs,
                        learning_rate=learning_rate,
                        hidden_size=hidden_size,
                        num_layers=num_layers,
                        activation=activation,
                    )
                    summaries.append(summary)

    # Die beste Konfiguration steht in beiden Ausgabedateien an erster Stelle.
    summaries.sort(
        key=lambda summary: summary.get(
            "test_f1_macro_mean",
            summary["test_accuracy_mean"],
        ),
        reverse=True,
    )
    save_tuning_summary(summaries, output_dir, file_stem)
    return summaries
