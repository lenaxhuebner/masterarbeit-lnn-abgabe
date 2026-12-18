"""EHUNAM dataset adapter, encoded model factory, and command-line entry."""

from pathlib import Path
from typing import Any
import argparse
import csv
import json

import numpy as np
from torch import nn

from src.data.ehunam.dataset import (
    ACTIVITIES,
    DEFAULT_DATA_ROOT,
    EHUNAMWindowDataset,
    collate_ehunam_windows,
)
from src.data.ehunam.normalization import normalization_path_for_manifest
from src.data.ehunam.loso import (
    DEFAULT_OUTPUT_DIR as DEFAULT_LOSO_MANIFEST_DIR,
    DEFAULT_SUBJECTS as DEFAULT_LOSO_SUBJECTS,
    SPLIT_PROTOCOL as LOSO_SPLIT_PROTOCOL,
)
from src.experiments.config_runner import run_config as _run_config
from src.experiments.runner import (
    ExperimentDatasetBundle,
    build_temporal_model,
    run_experiment as _run_experiment,
    run_multiple_seeds as _run_multiple_seeds,
)
from src.models import (
    CausalResidualTemporalConv,
    CSICNNEncoder,
    CSIDualMLPEncoder,
    CSIMLPEncoder,
    EncoderTemporalClassifier,
)


DEFAULT_DATASET_PATH = Path(
    "data/manifests/ehunam/loso/fold_test_f.csv"
)
DEFAULT_RESULTS_DIR = Path("results/ehunam/runs")
DEFAULT_LOSO_RESULTS_DIR = Path("results/ehunam/runs/loso")
SUPPORTED_ENCODERS = ("cnn", "mlp", "dual_mlp")


def load_ehunam_experiment_dataset(
    dataset_path: str | Path,
    seed: int,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    feature_representation: str = "amplitude",
    normalization_path: str | Path | None = None,
) -> ExperimentDatasetBundle:
    """Load stored person splits; the seed must not alter their membership."""
    # Anders als beim Toy-Zufallssplit ist die EHUNAM-Zuordnung bereits in der
    # CSV festgeschrieben. Der Seed darf daher keine Personen neu verteilen.
    del seed
    uses_standard_data_root = Path(data_root).resolve() == DEFAULT_DATA_ROOT.resolve()
    effective_normalization_path = (
        Path(normalization_path)
        if normalization_path is not None
        else (
            normalization_path_for_manifest(dataset_path, feature_representation)
            if uses_standard_data_root
            else None
        )
    )
    dataset = EHUNAMWindowDataset(
        dataset_path,
        data_root,
        normalization_path=effective_normalization_path,
        require_normalization=uses_standard_data_root,
        feature_representation=feature_representation,
    )
    assignments = dataset.split_assignments
    protocols = {row.get("split_protocol", "") for row in dataset.rows}
    is_loso = protocols == {LOSO_SPLIT_PROTOCOL}
    first_row = dataset.rows[0]
    window_seconds = (
        float(first_row["window_end_seconds"])
        - float(first_row["window_start_seconds"])
        if "window_end_seconds" in first_row
        and "window_start_seconds" in first_row
        else 1.0
    )
    window_stride_seconds = window_seconds
    if "window_start_seconds" in first_row:
        for row in dataset.rows[1:]:
            if row["relative_path"] != first_row["relative_path"]:
                break
            if "window_start_seconds" not in row:
                continue
            candidate_stride = float(row["window_start_seconds"]) - float(
                first_row["window_start_seconds"]
            )
            if candidate_stride > 0:
                window_stride_seconds = candidate_stride
                break
    window_variant = f"windows_{window_seconds:g}s"
    if not np.isclose(window_stride_seconds, window_seconds):
        window_variant += f"_stride_{window_stride_seconds:g}s"
    # Das neutrale Bundle ist die einzige Schnittstelle, die der gemeinsame
    # Experiment-Runner vom datensatzspezifischen Code kennen muss.
    return ExperimentDatasetBundle(
        dataset=dataset,
        labels=dataset.labels,
        # flatnonzero uebersetzt die gespeicherten Splitnamen in Dataset-Indizes.
        train_indices=np.flatnonzero(assignments == "train"),
        validation_indices=np.flatnonzero(assignments == "validation"),
        test_indices=np.flatnonzero(assignments == "test"),
        dataset_variant=(
            f"ehunam_irregular_sets_05_06_{window_variant}"
            if feature_representation == "amplitude"
            else f"ehunam_irregular_sets_05_06_{window_variant}_"
            f"{feature_representation}"
        ),
        split_strategy=(
            LOSO_SPLIT_PROTOCOL
            if is_loso
            else "stored_subject_and_recording_group_split"
        ),
        input_size=dataset.input_size,
        num_classes=dataset.num_classes,
        sequence_lengths=np.asarray(
            [int(row["frame_count"]) for row in dataset.rows], dtype=np.int64
        ),
        collate_fn=collate_ehunam_windows,
        metadata={
            "activities": list(ACTIVITIES),
            "window_seconds": window_seconds,
            "window_stride_seconds": window_stride_seconds,
            "feature_representation": feature_representation,
            "phase_processing": (
                "framewise_linear_regression_transformation_no_temporal_smoothing"
                if "phase_lrt" in feature_representation
                else None
            ),
            "temporal_aggregation": False,
            "quality_filter": None,
            "normalization": (
                "train_split_per_subcarrier_standardization"
                if feature_representation == "amplitude"
                else "train_split_per_feature_standardization"
            ),
            "normalization_path": str(dataset.normalization_path)
            if dataset.normalization_path is not None
            else None,
            "normalization_receiver_specific": False,
            "outer_test_subject": dataset.rows[0].get("outer_test_subject")
            if is_loso
            else None,
            "validation_fraction": float(
                dataset.rows[0].get("validation_fraction", 0.2)
            )
            if is_loso
            else None,
            "validation_unit": "recording_group" if is_loso else None,
        },
    )


def build_ehunam_model(
    *,
    encoder_name: str = "cnn",
    encoder_output_size: int = 32,
    encoder_hidden_size: int = 64,
    encoder_dropout: float = 0.0,
    encoder_activation: str = "relu",
    encoder_num_layers: int = 2,
    encoder_amplitude_output_size: int | None = None,
    encoder_phase_output_size: int | None = None,
    encoder_fusion_mode: str = "concatenate",
    encoder_cnn_channels: tuple[int, ...] = (8, 16),
    encoder_cnn_kernel_size: int = 5,
    encoder_cnn_pooled_subcarriers: int = 8,
    temporal_conv_enabled: bool = False,
    temporal_conv_kernel_size: int = 3,
    temporal_conv_dropout: float = 0.0,
    **temporal_settings: Any,
) -> nn.Module:
    """Build ``CSI encoder -> temporal classifier`` for EHUNAM."""
    input_size = int(temporal_settings["input_size"])
    if encoder_name == "cnn":
        encoder = CSICNNEncoder(
            input_size=input_size,
            output_size=encoder_output_size,
            hidden_channels=encoder_cnn_channels,
            kernel_size=encoder_cnn_kernel_size,
            pooled_subcarriers=encoder_cnn_pooled_subcarriers,
            dropout=encoder_dropout,
            activation=encoder_activation,
        )
    elif encoder_name == "mlp":
        encoder = CSIMLPEncoder(
            input_size=input_size,
            hidden_size=encoder_hidden_size,
            output_size=encoder_output_size,
            dropout=encoder_dropout,
            activation=encoder_activation,
            num_layers=encoder_num_layers,
        )
    elif encoder_name == "dual_mlp":
        encoder = CSIDualMLPEncoder(
            input_size=input_size,
            hidden_size=encoder_hidden_size,
            branch_output_size=encoder_output_size,
            amplitude_output_size=encoder_amplitude_output_size,
            phase_output_size=encoder_phase_output_size,
            output_size=encoder_output_size,
            dropout=encoder_dropout,
            activation=encoder_activation,
            num_layers=encoder_num_layers,
            fusion_mode=encoder_fusion_mode,
        )
    else:
        raise ValueError(
            f"encoder_name must be one of {SUPPORTED_ENCODERS}, got {encoder_name!r}"
        )

    # Das Zeitmodell sieht die komprimierte Merkmalsdimension, nicht die 241
    # urspruenglichen Subtraeger. Zeitabstaende und Laengen reicht der Wrapper
    # unveraendert vom EHUNAM-Batch weiter.
    temporal_settings["input_size"] = encoder_output_size
    temporal_model = build_temporal_model(**temporal_settings)
    temporal_feature_encoder = (
        CausalResidualTemporalConv(
            feature_size=encoder_output_size,
            kernel_size=temporal_conv_kernel_size,
            dropout=temporal_conv_dropout,
        )
        if temporal_conv_enabled
        else None
    )
    model = EncoderTemporalClassifier(
        encoder,
        temporal_model,
        temporal_feature_encoder=temporal_feature_encoder,
    )
    model.experiment_metadata = {
        "architecture": "encoder_temporal",
        "encoder_name": encoder_name,
        "encoder_output_size": encoder_output_size,
        "encoder_hidden_size": encoder_hidden_size
        if encoder_name in ("mlp", "dual_mlp")
        else None,
        "encoder_dropout": encoder_dropout,
        "encoder_activation": encoder_activation,
        "encoder_num_layers": encoder_num_layers
        if encoder_name in ("mlp", "dual_mlp")
        else None,
        "encoder_fusion": encoder_fusion_mode
        if encoder_name == "dual_mlp"
        else None,
        "encoder_amplitude_output_size": encoder_amplitude_output_size
        if encoder_name == "dual_mlp"
        else None,
        "encoder_phase_output_size": encoder_phase_output_size
        if encoder_name == "dual_mlp"
        else None,
        "encoder_cnn_channels": list(encoder_cnn_channels)
        if encoder_name == "cnn"
        else None,
        "encoder_cnn_kernel_size": encoder_cnn_kernel_size
        if encoder_name == "cnn"
        else None,
        "encoder_cnn_pooled_subcarriers": encoder_cnn_pooled_subcarriers
        if encoder_name == "cnn"
        else None,
        "temporal_conv_enabled": temporal_conv_enabled,
        "temporal_conv_kernel_size": temporal_conv_kernel_size
        if temporal_conv_enabled
        else None,
        "temporal_conv_dropout": temporal_conv_dropout
        if temporal_conv_enabled
        else None,
        "temporal_conv_causal": True if temporal_conv_enabled else None,
    }
    return model


def _factory_with_encoder_settings(
    encoder_name: str,
    encoder_output_size: int,
    encoder_hidden_size: int,
    encoder_dropout: float,
    encoder_activation: str,
    encoder_num_layers: int,
    encoder_amplitude_output_size: int | None,
    encoder_phase_output_size: int | None,
    encoder_fusion_mode: str,
    encoder_cnn_channels: tuple[int, ...],
    encoder_cnn_kernel_size: int,
    encoder_cnn_pooled_subcarriers: int,
    temporal_conv_enabled: bool,
    temporal_conv_kernel_size: int,
    temporal_conv_dropout: float,
):
    def factory(**temporal_settings: Any) -> nn.Module:
        return build_ehunam_model(
            encoder_name=encoder_name,
            encoder_output_size=encoder_output_size,
            encoder_hidden_size=encoder_hidden_size,
            encoder_dropout=encoder_dropout,
            encoder_activation=encoder_activation,
            encoder_num_layers=encoder_num_layers,
            encoder_amplitude_output_size=encoder_amplitude_output_size,
            encoder_phase_output_size=encoder_phase_output_size,
            encoder_fusion_mode=encoder_fusion_mode,
            encoder_cnn_channels=encoder_cnn_channels,
            encoder_cnn_kernel_size=encoder_cnn_kernel_size,
            encoder_cnn_pooled_subcarriers=encoder_cnn_pooled_subcarriers,
            temporal_conv_enabled=temporal_conv_enabled,
            temporal_conv_kernel_size=temporal_conv_kernel_size,
            temporal_conv_dropout=temporal_conv_dropout,
            **temporal_settings,
        )

    return factory


def _bind_ehunam_model_factory(kwargs: dict[str, Any]) -> None:
    feature_representation = str(
        kwargs.pop("feature_representation", "amplitude")
    )
    normalization_path = kwargs.pop("normalization_path", None)
    encoder_name = kwargs.pop("encoder_name", "cnn")
    encoder_output_size = int(kwargs.pop("encoder_output_size", 32))
    encoder_hidden_size = int(kwargs.pop("encoder_hidden_size", 64))
    encoder_dropout = float(kwargs.pop("encoder_dropout", 0.0))
    encoder_activation = str(kwargs.pop("encoder_activation", "relu"))
    encoder_num_layers = int(kwargs.pop("encoder_num_layers", 2))
    encoder_amplitude_output_size = kwargs.pop(
        "encoder_amplitude_output_size", None
    )
    if encoder_amplitude_output_size is not None:
        encoder_amplitude_output_size = int(encoder_amplitude_output_size)
    encoder_phase_output_size = kwargs.pop("encoder_phase_output_size", None)
    if encoder_phase_output_size is not None:
        encoder_phase_output_size = int(encoder_phase_output_size)
    encoder_fusion_mode = str(
        kwargs.pop("encoder_fusion_mode", "concatenate")
    )
    raw_cnn_channels = kwargs.pop("encoder_cnn_channels", (8, 16))
    if not isinstance(raw_cnn_channels, (list, tuple)):
        raise ValueError("encoder_cnn_channels must be a list of integers")
    encoder_cnn_channels = tuple(int(value) for value in raw_cnn_channels)
    encoder_cnn_kernel_size = int(kwargs.pop("encoder_cnn_kernel_size", 5))
    encoder_cnn_pooled_subcarriers = int(
        kwargs.pop("encoder_cnn_pooled_subcarriers", 8)
    )
    temporal_conv_enabled = bool(kwargs.pop("temporal_conv_enabled", False))
    temporal_conv_kernel_size = int(kwargs.pop("temporal_conv_kernel_size", 3))
    temporal_conv_dropout = float(kwargs.pop("temporal_conv_dropout", 0.0))

    def dataset_loader(dataset_path: str | Path, seed: int) -> ExperimentDatasetBundle:
        return load_ehunam_experiment_dataset(
            dataset_path,
            seed,
            feature_representation=feature_representation,
            normalization_path=normalization_path,
        )

    kwargs["dataset_loader"] = dataset_loader
    kwargs["model_factory"] = _factory_with_encoder_settings(
        encoder_name,
        encoder_output_size,
        encoder_hidden_size,
        encoder_dropout,
        encoder_activation,
        encoder_num_layers,
        encoder_amplitude_output_size,
        encoder_phase_output_size,
        encoder_fusion_mode,
        encoder_cnn_channels,
        encoder_cnn_kernel_size,
        encoder_cnn_pooled_subcarriers,
        temporal_conv_enabled,
        temporal_conv_kernel_size,
        temporal_conv_dropout,
    )


def run_experiment(*args: Any, **kwargs: Any) -> dict[str, object]:
    """Run one encoded temporal model on the stored EHUNAM splits."""
    if len(args) < 2:
        kwargs.setdefault("dataset_path", DEFAULT_DATASET_PATH)
    if len(args) < 3:
        kwargs.setdefault("results_dir", DEFAULT_RESULTS_DIR)
    _bind_ehunam_model_factory(kwargs)
    return _run_experiment(*args, **kwargs)


def run_multiple_seeds(*args: Any, **kwargs: Any) -> dict[str, object]:
    """Run several seeds with the same EHUNAM encoder configuration."""
    if len(args) < 3:
        kwargs.setdefault("dataset_path", DEFAULT_DATASET_PATH)
    if len(args) < 4:
        kwargs.setdefault("results_dir", DEFAULT_RESULTS_DIR)
    _bind_ehunam_model_factory(kwargs)
    return _run_multiple_seeds(*args, **kwargs)


def run_overfit(settings_path: str | Path) -> dict[str, object]:
    """Run one diagnostic config without evaluating the held-out test split."""
    result = _run_config(
        settings_path=settings_path,
        run_multiple_seeds=run_multiple_seeds,
        evaluate_test=False,
    )
    if "model_name" not in result:
        raise ValueError("Overfit diagnostics require a single-model config")
    return result  # type: ignore[return-value]


def _as_model_results(
    result: dict[str, object] | dict[str, dict[str, object]],
) -> dict[str, dict[str, object]]:
    """Normalize single-model and parameter-budget config results."""
    if "model_name" in result:
        model_name = str(result["model_name"])
        return {model_name: result}
    return result  # type: ignore[return-value]


def aggregate_loso_results(
    fold_results: dict[
        str, dict[str, object] | dict[str, dict[str, object]]
    ],
) -> dict[str, object]:
    """Aggregate outer test metrics with equal weight for every subject."""
    if not fold_results:
        raise ValueError("fold_results must not be empty")

    by_model: dict[str, list[dict[str, object]]] = {}
    expected_models: set[str] | None = None
    for test_subject, result in fold_results.items():
        model_results = _as_model_results(result)
        current_models = set(model_results)
        if expected_models is None:
            expected_models = current_models
        elif current_models != expected_models:
            raise ValueError(
                f"Fold {test_subject} has inconsistent models: "
                f"{sorted(current_models)}, expected {sorted(expected_models)}"
            )
        for model_name, model_result in model_results.items():
            by_model.setdefault(model_name, []).append(
                {
                    "test_subject": test_subject,
                    "test_f1_macro": float(model_result["test_f1_macro_mean"]),
                    "test_accuracy": float(model_result["test_accuracy_mean"]),
                    "test_loss": float(model_result["test_loss_mean"]),
                    "train_accuracy_at_best_epoch": float(
                        model_result["train_accuracy_at_best_epoch_mean"]
                    ),
                    "max_train_accuracy": float(
                        model_result["max_train_accuracy_mean"]
                    ),
                    "final_train_accuracy": float(
                        model_result["final_train_accuracy_mean"]
                    ),
                    "best_checkpoint_train_accuracy": float(
                        model_result["best_checkpoint_train_accuracy_mean"]
                    ),
                    "validation_f1_macro": float(
                        model_result["best_val_f1_macro_mean"]
                    ),
                    "validation_accuracy": float(
                        model_result["best_val_accuracy_mean"]
                    ),
                    "validation_loss": float(
                        model_result["best_val_loss_mean"]
                    ),
                    "best_epoch_median": float(
                        model_result["best_epoch_median"]
                    ),
                    "seed_summary": model_result,
                }
            )

    models = {}
    for model_name, folds in by_model.items():
        metric_values = {
            name: np.asarray([float(fold[name]) for fold in folds], dtype=float)
            for name in (
                "test_f1_macro",
                "test_accuracy",
                "test_loss",
                "train_accuracy_at_best_epoch",
                "max_train_accuracy",
                "final_train_accuracy",
                "best_checkpoint_train_accuracy",
                "validation_f1_macro",
                "validation_accuracy",
                "validation_loss",
            )
        }
        epoch_values = np.asarray(
            [fold["best_epoch_median"] for fold in folds], dtype=float
        )
        ddof = 1 if len(folds) > 1 else 0
        summary: dict[str, object] = {
            "test_subjects": [str(fold["test_subject"]) for fold in folds],
            "recommended_epochs_median": int(round(float(np.median(epoch_values)))),
            "folds": folds,
        }
        for name, values in metric_values.items():
            summary[f"{name}_mean"] = float(values.mean())
            summary[f"{name}_std"] = float(values.std(ddof=ddof))
            summary[f"{name}_median"] = float(np.median(values))
        models[model_name] = summary

    return {
        "protocol": LOSO_SPLIT_PROTOCOL,
        "selection_metric": "test_f1_macro_mean_across_subjects",
        "checkpoint_selection_metric": "validation_loss",
        "metric_terminology": {
            "training": "80_percent_of_non_test_recording_groups",
            "validation": (
                "20_percent_of_non_test_recording_groups_for_checkpoint_"
                "selection_and_early_stopping"
            ),
            "test": "all_data_from_the_held_out_subject",
        },
        "validation_strategy": (
            "approximately_20_percent_of_non_test_recording_groups_"
            "stratified_by_activity"
        ),
        "test_subjects": list(fold_results),
        "test_evaluated": True,
        "models": models,
    }


def run_loso(
    settings_path: str | Path,
    manifest_dir: str | Path = DEFAULT_LOSO_MANIFEST_DIR,
    results_dir: str | Path = DEFAULT_LOSO_RESULTS_DIR,
    selected_models: tuple[str, ...] | None = None,
    epochs_override: int | None = None,
    early_stopping_patience: int | None = None,
    test_subjects: tuple[str, ...] = DEFAULT_LOSO_SUBJECTS,
    seeds_override: tuple[int, ...] | None = None,
) -> dict[str, object]:
    """Run one or all EHUNAM outer subject-holdout folds."""
    manifest_dir = Path(manifest_dir)
    results_dir = Path(results_dir)
    if not test_subjects:
        raise ValueError("test_subjects must not be empty")
    unknown_subjects = set(test_subjects).difference(DEFAULT_LOSO_SUBJECTS)
    if unknown_subjects:
        raise ValueError(
            "Unknown LOSO test subjects: "
            + ", ".join(sorted(unknown_subjects))
        )
    manifests = {
        subject: manifest_dir / f"fold_test_{subject}.csv"
        for subject in test_subjects
    }
    missing = [str(path) for path in manifests.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing LOSO manifests: " + ", ".join(missing))

    fold_results = {}
    for test_subject, manifest_path in manifests.items():
        print("\n" + "=" * 72)
        print(f"LOSO: test subject {test_subject}")
        print("=" * 72)
        fold_results[test_subject] = _run_config(
            settings_path=settings_path,
            run_multiple_seeds=run_multiple_seeds,
            dataset_path=manifest_path,
            results_dir=results_dir / f"fold_test_{test_subject}",
            selected_models=selected_models,
            epochs_override=epochs_override,
            early_stopping_patience=early_stopping_patience,
            evaluate_test=True,
            seeds_override=seeds_override,
        )

    aggregate = aggregate_loso_results(fold_results)
    aggregate["settings_path"] = str(settings_path)
    aggregate["manifest_dir"] = str(manifest_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "loso_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(aggregate, handle, indent=2)

    rows = []
    for model_name, model_summary in aggregate["models"].items():
        for fold in model_summary["folds"]:
            rows.append(
                {
                    "model_name": model_name,
                    "test_subject": fold["test_subject"],
                    "test_f1_macro": fold["test_f1_macro"],
                    "test_accuracy": fold["test_accuracy"],
                    "test_loss": fold["test_loss"],
                    "train_accuracy_at_best_epoch": fold[
                        "train_accuracy_at_best_epoch"
                    ],
                    "max_train_accuracy": fold["max_train_accuracy"],
                    "final_train_accuracy": fold["final_train_accuracy"],
                    "best_checkpoint_train_accuracy": fold[
                        "best_checkpoint_train_accuracy"
                    ],
                    "validation_f1_macro": fold["validation_f1_macro"],
                    "validation_accuracy": fold["validation_accuracy"],
                    "validation_loss": fold["validation_loss"],
                    "best_epoch_median": fold["best_epoch_median"],
                }
            )
    csv_path = results_dir / "loso_folds.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"LOSO summary saved to: {summary_path}")
    print(f"LOSO fold metrics saved to: {csv_path}")
    return aggregate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run encoded EHUNAM experiments.")
    commands = parser.add_subparsers(dest="command", required=True)

    loso_parser = commands.add_parser(
        "loso",
        help=(
            "Run one config on one or all outer test subjects with a "
            "recording-wise 80/20 train/validation split."
        ),
    )
    loso_parser.add_argument("--settings", required=True)
    loso_parser.add_argument("--model", action="append", dest="models")
    loso_parser.add_argument(
        "--manifest-dir", default=str(DEFAULT_LOSO_MANIFEST_DIR)
    )
    loso_parser.add_argument(
        "--results-dir", default=str(DEFAULT_LOSO_RESULTS_DIR)
    )
    loso_parser.add_argument("--epochs", type=int, default=None)
    loso_parser.add_argument(
        "--early-stopping-patience", type=int, default=None
    )
    loso_parser.add_argument(
        "--test-subject",
        choices=DEFAULT_LOSO_SUBJECTS,
        action="append",
        dest="test_subjects",
        help="Run this subject-holdout fold; repeat for a subset, omit for full LOSO.",
    )
    loso_parser.add_argument(
        "--seed",
        type=int,
        action="append",
        dest="seeds",
        help=(
            "Override the seeds from the settings file; repeat for multiple "
            "seeds. Useful for seed-major experiment queues."
        ),
    )
    overfit_parser = commands.add_parser(
        "overfit",
        help="Run a train-only memorization diagnostic from one JSON config.",
    )
    overfit_parser.add_argument("--settings", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "overfit":
        run_overfit(args.settings)
        return
    run_loso(
        settings_path=args.settings,
        manifest_dir=args.manifest_dir,
        results_dir=args.results_dir,
        selected_models=tuple(args.models) if args.models else None,
        epochs_override=args.epochs,
        early_stopping_patience=args.early_stopping_patience,
        test_subjects=tuple(args.test_subjects)
        if args.test_subjects is not None
        else DEFAULT_LOSO_SUBJECTS,
        seeds_override=tuple(args.seeds) if args.seeds is not None else None,
    )


if __name__ == "__main__":
    main()
