"""Toy-specific dataset adapter and default experiment entry points."""

from pathlib import Path
from typing import Any
import argparse

import numpy as np

from src.data.toy import ToyHARDataset
from src.experiments.config_runner import (
    run_config as _run_config,
    run_config_set as _run_config_set,
)
from src.experiments.runner import (
    ExperimentDatasetBundle,
    make_random_split_bundle,
    run_experiment as _run_experiment,
    run_multiple_seeds as _run_multiple_seeds,
)
from src.experiments.tuning import tune_hyperparameters as _tune_hyperparameters


DEFAULT_DATASET_PATH = Path("data/processed/toy/toy_dataset.npz")
DEFAULT_RESULTS_DIR = Path("results/toy/runs")
DEFAULT_PARAMETER_BUDGET_PATH = Path(
    "configs/toy/parameter_budget/parameter_budget_20k_settings.json"
)
FINAL_SETTINGS_PATHS = (
    Path("configs/toy/final/final_cfc_settings.json"),
    Path("configs/toy/final/final_cfc_autoncp_settings.json"),
    Path("configs/toy/final/final_gru_settings.json"),
    Path("configs/toy/final/final_lnn_settings.json"),
    Path("configs/toy/final/final_ltc_settings.json"),
)


def load_toy_experiment_dataset(
    dataset_path: str | Path,
    seed: int,
) -> ExperimentDatasetBundle:
    """Load a Toy dataset and preserve stored group splits when available."""
    # Nur dieser Adapter kennt das NPZ-Format des Toy-Datensatzes. Der gemeinsame
    # Runner erhält anschließend ausschließlich das neutrale Dataset-Bundle.
    dataset_path = Path(dataset_path)
    dataset = ToyHARDataset(dataset_path)

    with np.load(dataset_path) as dataset_file:
        dataset_variant = (
            str(dataset_file["sampling_mode"].item())
            if "sampling_mode" in dataset_file.files
            else dataset_path.stem
        )
        if "interpolated" in dataset_path.stem:
            dataset_variant = f"{dataset_variant}_interpolated"

        metadata: dict[str, object] = {}
        if "noise_std" in dataset_file.files:
            metadata["noise_std"] = float(dataset_file["noise_std"])

        # Neuere Toy-Dateien können bereits reproduzierbare Gruppensplits
        # enthalten. Bei älteren Dateien verwenden wir den gemeinsamen Zufallssplit.
        if "split_assignments" not in dataset_file.files:
            return make_random_split_bundle(
                dataset=dataset,
                labels=dataset.labels,
                dataset_path=dataset_path,
                seed=seed,
                input_size=int(dataset.signals.shape[2]),
                num_classes=int(np.unique(dataset.labels).size),
                dataset_variant=dataset_variant,
                metadata=metadata,
            )

        assignments = dataset_file["split_assignments"].astype(str)

    if assignments.shape != (len(dataset),):
        raise ValueError("split_assignments must contain one entry per sample")
    expected_splits = {"train", "validation", "test"}
    if set(np.unique(assignments)) != expected_splits:
        raise ValueError(
            "split_assignments must contain train, validation, and test"
        )

    return ExperimentDatasetBundle(
        dataset=dataset,
        labels=np.asarray(dataset.labels),
        train_indices=np.flatnonzero(assignments == "train"),
        validation_indices=np.flatnonzero(assignments == "validation"),
        test_indices=np.flatnonzero(assignments == "test"),
        dataset_variant=dataset_variant,
        split_strategy="stored_group_split",
        input_size=int(dataset.signals.shape[2]),
        num_classes=int(np.unique(dataset.labels).size),
        metadata=metadata,
    )


def run_experiment(*args: Any, **kwargs: Any) -> dict[str, object]:
    """Run one experiment using the Toy dataset adapter."""
    # Die Wrapper ergänzen nur Toy-Defaults. Die Trainingsimplementierung bleibt
    # vollständig in src.experiments.runner.
    if len(args) < 2:
        kwargs.setdefault("dataset_path", DEFAULT_DATASET_PATH)
    if len(args) < 3:
        kwargs.setdefault("results_dir", DEFAULT_RESULTS_DIR)
    kwargs["dataset_loader"] = load_toy_experiment_dataset
    return _run_experiment(*args, **kwargs)


def run_multiple_seeds(*args: Any, **kwargs: Any) -> dict[str, object]:
    """Run several seeds using the Toy dataset adapter."""
    if len(args) < 3:
        kwargs.setdefault("dataset_path", DEFAULT_DATASET_PATH)
    if len(args) < 4:
        kwargs.setdefault("results_dir", DEFAULT_RESULTS_DIR)
    kwargs["dataset_loader"] = load_toy_experiment_dataset
    return _run_multiple_seeds(*args, **kwargs)


def _run_default(
    model_name: str,
    result_name: str,
    seeds: tuple[int, ...],
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    **model_settings: object,
) -> dict[str, object]:
    # Alle vordefinierten Toy-Läufe verwenden dieselbe kleine Hilfsfunktion,
    # damit sich nur Modellparameter und Zielordner unterscheiden.
    return run_multiple_seeds(
        seeds=seeds,
        model_name=model_name,
        dataset_path=dataset_path,
        results_dir=DEFAULT_RESULTS_DIR / result_name,
        **model_settings,
    )


def run_cfc_experiment(
    seeds: tuple[int, ...] = (1, 2, 3),
    hidden_size: int = 64,
    learning_rate: float = 3e-4,
    num_layers: int = 1,
    activation: str = "tanh",
) -> dict[str, object]:
    return _run_default(
        "cfc", "cfc", seeds, hidden_size=hidden_size,
        learning_rate=learning_rate, num_layers=num_layers,
        activation=activation,
    )


def run_cfc_autoncp_experiment(
    seeds: tuple[int, ...] = (1, 2, 3),
    hidden_size: int = 64,
    learning_rate: float = 7e-4,
    sparsity_level: float = 0.2,
) -> dict[str, object]:
    return _run_default(
        "cfc_autoncp", "cfc_autoncp", seeds, hidden_size=hidden_size,
        learning_rate=learning_rate, wiring_sparsity_level=sparsity_level,
    )


def run_lnn_experiment(
    seeds: tuple[int, ...] = (1, 2, 3),
    hidden_size: int = 64,
    learning_rate: float = 1e-4,
    num_layers: int = 1,
    activation: str = "tanh",
) -> dict[str, object]:
    return _run_default(
        "lnn", "lnn", seeds, hidden_size=hidden_size,
        learning_rate=learning_rate, num_layers=num_layers,
        activation=activation,
    )


def run_ltc_experiment(
    seeds: tuple[int, ...] = (1, 2, 3),
    hidden_size: int = 32,
    learning_rate: float = 7e-4,
    num_layers: int = 1,
    ode_unfolds: int = 6,
) -> dict[str, object]:
    return _run_default(
        "ltc", "ltc", seeds, hidden_size=hidden_size,
        learning_rate=learning_rate, num_layers=num_layers,
        ode_unfolds=ode_unfolds,
    )


def run_gru_baseline(
    seeds: tuple[int, ...] = (1, 2, 3),
    hidden_size: int = 64,
    learning_rate: float = 1e-4,
    num_layers: int = 1,
    activation: str = "tanh",
) -> dict[str, object]:
    return _run_default(
        "gru", "gru", seeds, hidden_size=hidden_size,
        learning_rate=learning_rate, num_layers=num_layers,
        activation=activation,
    )


def run_lstm_baseline(
    seeds: tuple[int, ...] = (1, 2, 3),
    hidden_size: int = 32,
    learning_rate: float = 7e-4,
    num_layers: int = 2,
) -> dict[str, object]:
    return _run_default(
        "lstm", "lstm", seeds, hidden_size=hidden_size,
        learning_rate=learning_rate, num_layers=num_layers,
    )


def run_cnn_lstm_experiment(
    seeds: tuple[int, ...] = (1, 2, 3),
    hidden_size: int = 32,
    learning_rate: float = 7e-4,
    num_layers: int = 2,
    cnn_channels: int = 32,
    cnn_kernel_size: int = 3,
    activation: str = "relu",
) -> dict[str, object]:
    return _run_default(
        "cnn_lstm", "cnn_lstm", seeds, hidden_size=hidden_size,
        learning_rate=learning_rate, num_layers=num_layers,
        cnn_channels=cnn_channels, cnn_kernel_size=cnn_kernel_size,
        activation=activation,
    )


def run_gru_interpolated_baseline(
    seeds: tuple[int, ...] = (1, 2, 3),
    hidden_size: int = 64,
    learning_rate: float = 1e-4,
    num_layers: int = 1,
    activation: str = "tanh",
) -> dict[str, object]:
    return _run_default(
        "gru", "gru_interpolated", seeds,
        dataset_path="data/processed/toy/toy_dataset_interpolated.npz",
        hidden_size=hidden_size, learning_rate=learning_rate,
        num_layers=num_layers, activation=activation,
    )


def run_all_default_experiments(seeds: tuple[int, ...] = (1, 2, 3)) -> None:
    run_cfc_experiment(seeds=seeds)
    run_cfc_autoncp_experiment(seeds=seeds)
    run_cnn_lstm_experiment(seeds=seeds)
    run_lnn_experiment(seeds=seeds)
    run_gru_baseline(seeds=seeds)
    run_gru_interpolated_baseline(seeds=seeds)


def run_final_settings(
    dataset_path: str | Path,
    results_dir: str | Path,
    training_data_fraction: float = 1.0,
    epochs_override: int | None = None,
    early_stopping_patience: int | None = None,
) -> dict[str, dict[str, object]]:
    # Die fünf finalen JSON-Dateien werden auf exakt demselben Dataset ausgeführt.
    return _run_config_set(
        settings_paths=FINAL_SETTINGS_PATHS,
        run_multiple_seeds=run_multiple_seeds,
        dataset_path=dataset_path,
        results_dir=results_dir,
        training_data_fraction=training_data_fraction,
        epochs_override=epochs_override,
        early_stopping_patience=early_stopping_patience,
    )


def run_parameter_budget(
    settings_path: str | Path = DEFAULT_PARAMETER_BUDGET_PATH,
    selected_models: tuple[str, ...] | None = None,
) -> dict[str, dict[str, object]]:
    # Der gemeinsame Config-Runner erkennt die models-Liste automatisch als
    # Parameterbudget und validiert geplante sowie tatsächliche Parameterzahlen.
    result = _run_config(
        settings_path=settings_path,
        run_multiple_seeds=run_multiple_seeds,
        selected_models=selected_models,
    )
    if "model_name" in result:
        raise ValueError(f"Expected a parameter-budget config: {settings_path}")
    return result


def tune_hyperparameters(
    model_name: str,
    hidden_sizes: tuple[int, ...],
    learning_rates: tuple[float, ...],
    num_layers_options: tuple[int, ...] = (1,),
    activations: tuple[str, ...] = ("tanh",),
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    output_dir: str | Path | None = None,
    seeds: tuple[int, ...] = (1, 2, 3),
    epochs: int = 20,
    batch_size: int = 32,
    file_stem: str | None = None,
) -> list[dict[str, object]]:
    # Hier werden nur die Toy-Standardpfade ergänzt; die Grid-Search ist gemeinsam.
    output_dir = output_dir or Path("results/toy/tuning") / model_name
    return _tune_hyperparameters(
        model_name=model_name,
        hidden_sizes=hidden_sizes,
        learning_rates=learning_rates,
        num_layers_options=num_layers_options,
        activations=activations,
        dataset_path=dataset_path,
        output_dir=output_dir,
        seeds=seeds,
        epochs=epochs,
        batch_size=batch_size,
        file_stem=file_stem,
        run_multiple_seeds=run_multiple_seeds,
    )


MODEL_RUNNERS = {
    "cfc": run_cfc_experiment,
    "cfc_autoncp": run_cfc_autoncp_experiment,
    "cnn_lstm": run_cnn_lstm_experiment,
    "gru": run_gru_baseline,
    "gru_interpolated": run_gru_interpolated_baseline,
    "lnn": run_lnn_experiment,
    "lstm": run_lstm_baseline,
    "ltc": run_ltc_experiment,
}


def parse_args() -> argparse.Namespace:
    # Ein einziger Toy-Einstiegspunkt ersetzt die früheren separaten Startskripte.
    parser = argparse.ArgumentParser(description="Run Toy experiments.")
    commands = parser.add_subparsers(dest="command", required=True)

    model_parser = commands.add_parser("model", help="Run one default model.")
    model_parser.add_argument("model_name", choices=MODEL_RUNNERS)
    model_parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])

    config_parser = commands.add_parser(
        "config",
        help="Run a single-model or parameter-budget JSON config.",
    )
    config_parser.add_argument("--settings", required=True)
    config_parser.add_argument("--model", action="append", dest="models")
    config_parser.add_argument("--dataset", default=None)
    config_parser.add_argument("--results-dir", default=None)

    final_parser = commands.add_parser("final", help="Run all final Toy configs.")
    final_parser.add_argument(
        "--dataset",
        default="data/processed/toy/toy_dataset_regular_3s.npz",
    )
    final_parser.add_argument(
        "--results-dir",
        default="results/toy/runs/regular_3s_final",
    )
    final_parser.add_argument("--training-data-fraction", type=float, default=1.0)
    final_parser.add_argument("--epochs", type=int, default=None)
    final_parser.add_argument("--early-stopping-patience", type=int, default=None)

    tune_parser = commands.add_parser("tune", help="Run a Toy grid search.")
    tune_parser.add_argument("model_name")
    tune_parser.add_argument("--hidden-size", action="append", type=int, required=True)
    tune_parser.add_argument(
        "--learning-rate", action="append", type=float, required=True
    )
    tune_parser.add_argument("--num-layers", action="append", type=int, default=[1])
    tune_parser.add_argument("--activation", action="append", default=["tanh"])
    tune_parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    tune_parser.add_argument("--output-dir", default=None)
    tune_parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    tune_parser.add_argument("--epochs", type=int, default=20)
    tune_parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "model":
        MODEL_RUNNERS[args.model_name](seeds=tuple(args.seeds))
    elif args.command == "config":
        _run_config(
            settings_path=args.settings,
            run_multiple_seeds=run_multiple_seeds,
            dataset_path=args.dataset,
            results_dir=args.results_dir,
            selected_models=tuple(args.models) if args.models else None,
        )
    elif args.command == "final":
        run_final_settings(
            dataset_path=args.dataset,
            results_dir=args.results_dir,
            training_data_fraction=args.training_data_fraction,
            epochs_override=args.epochs,
            early_stopping_patience=args.early_stopping_patience,
        )
    elif args.command == "tune":
        tune_hyperparameters(
            model_name=args.model_name,
            hidden_sizes=tuple(args.hidden_size),
            learning_rates=tuple(args.learning_rate),
            num_layers_options=tuple(args.num_layers),
            activations=tuple(args.activation),
            dataset_path=args.dataset,
            output_dir=args.output_dir,
            seeds=tuple(args.seeds),
            epochs=args.epochs,
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
