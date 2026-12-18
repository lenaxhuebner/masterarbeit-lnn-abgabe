"""Load experiment JSON files and dispatch them to the shared runner."""

from collections.abc import Callable, Iterable
from pathlib import Path
import json


MultiSeedRunner = Callable[..., dict[str, object]]


def _load_settings(settings_path: str | Path) -> dict[str, object]:
    # Alle Experimentvarianten verwenden JSON-Objekte als gemeinsame
    # Schnittstelle. Listen oder andere JSON-Werte wären hier nicht eindeutig.
    path = Path(settings_path)
    with path.open(encoding="utf-8") as file:
        settings = json.load(file)
    if not isinstance(settings, dict):
        raise ValueError(f"Experiment settings must be a JSON object: {path}")
    return settings


def _optional_int(value: object) -> int | None:
    return None if value is None else int(value)


def _run_model_settings(
    model_settings: dict[str, object],
    common_settings: dict[str, object],
    run_multiple_seeds: MultiSeedRunner,
    dataset_path: str | Path,
    results_dir: str | Path,
    training_data_fraction: float,
    epochs_override: int | None,
    early_stopping_patience: int | None,
    evaluate_test: bool | None,
    seeds_override: tuple[int, ...] | None,
) -> dict[str, object]:
    # Modellparameter können entweder direkt im Einzelmodell-JSON oder als
    # Eintrag in der models-Liste eines Parameterbudgets stehen. Die gemeinsamen
    # Angaben wie Seeds und Epochen kommen deshalb separat aus common_settings.
    model_name = str(model_settings["model_name"])
    wiring = model_settings.get("wiring") or {}
    if not isinstance(wiring, dict):
        raise ValueError("wiring must be a JSON object")
    patience = (
        early_stopping_patience
        if early_stopping_patience is not None
        else _optional_int(common_settings.get("early_stopping_patience"))
    )

    # Datensatzspezifische Modelloptionen werden nur weitergereicht, wenn sie
    # konfiguriert sind. Toy-Konfigurationen bleiben dadurch unverändert, während
    # EHUNAM seinen CSI-Encoder vollständig im Ergebnis reproduzieren kann.
    optional_model_settings = {}
    for key in (
        "encoder_name",
        "encoder_output_size",
        "encoder_hidden_size",
        "encoder_dropout",
        "encoder_activation",
        "encoder_num_layers",
        "encoder_amplitude_output_size",
        "encoder_phase_output_size",
        "encoder_fusion_mode",
        "encoder_cnn_channels",
        "encoder_cnn_kernel_size",
        "encoder_cnn_pooled_subcarriers",
        "temporal_conv_enabled",
        "temporal_conv_kernel_size",
        "temporal_conv_dropout",
        "feature_representation",
        "processed_root",
        "normalization_path",
        "normalization_mode",
        "packet_loss_rate",
        "packet_loss_seed",
        "packet_loss_model",
        "packet_loss_burst_length",
        "packet_loss_resample_each_epoch",
        "packet_loss_rate_choices",
    ):
        if key in model_settings:
            optional_model_settings[key] = model_settings[key]
        elif key in common_settings:
            optional_model_settings[key] = common_settings[key]

    # Diese Funktion trainiert nicht selbst. Sie übersetzt die JSON-Felder nur
    # in die einheitlichen Argumente des injizierten Multi-Seed-Runners.
    return run_multiple_seeds(
        seeds=(
            seeds_override
            if seeds_override is not None
            else tuple(int(seed) for seed in common_settings["seeds"])
        ),
        model_name=model_name,
        dataset_path=dataset_path,
        results_dir=results_dir,
        batch_size=int(common_settings["batch_size"]),
        epochs=(
            epochs_override
            if epochs_override is not None
            else int(common_settings["epochs"])
        ),
        learning_rate=float(model_settings["learning_rate"]),
        hidden_size=int(model_settings["hidden_size"]),
        num_layers=int(model_settings["num_layers"]),
        activation=str(model_settings["activation"]),
        wiring_sparsity_level=float(
            wiring.get(
                "sparsity_level",
                model_settings.get("wiring_sparsity_level", 0.2),
            )
        ),
        ode_unfolds=int(model_settings.get("ode_unfolds", 6)),
        cnn_channels=int(model_settings.get("cnn_channels", 32)),
        cnn_kernel_size=int(model_settings.get("cnn_kernel_size", 3)),
        cfc_backbone_units=int(model_settings.get("cfc_backbone_units", 128)),
        cfc_backbone_layers=int(model_settings.get("cfc_backbone_layers", 1)),
        temporal_dropout=float(model_settings.get("temporal_dropout", 0.0)),
        lstm_aggregation=str(model_settings.get("lstm_aggregation", "last")),
        lstm_classifier_hidden_size=_optional_int(
            model_settings.get("lstm_classifier_hidden_size")
        ),
        lstm_classifier_dropout=float(
            model_settings.get("lstm_classifier_dropout", 0.0)
        ),
        lstm_bidirectional=bool(
            model_settings.get("lstm_bidirectional", False)
        ),
        loss_name=str(model_settings.get("loss_name", "cross_entropy")),
        focal_gamma=float(model_settings.get("focal_gamma", 2.0)),
        weight_decay=float(model_settings.get("weight_decay", 0.0)),
        lr_scheduler=str(model_settings.get("lr_scheduler", "none")),
        lr_scheduler_factor=float(
            model_settings.get("lr_scheduler_factor", 0.5)
        ),
        lr_scheduler_patience=int(
            model_settings.get("lr_scheduler_patience", 4)
        ),
        min_learning_rate=float(
            model_settings.get("min_learning_rate", 1e-5)
        ),
        lr_scheduler_t_max=_optional_int(
            model_settings.get("lr_scheduler_t_max")
        ),
        training_data_fraction=training_data_fraction,
        early_stopping_patience=patience,
        training_plateau_patience=_optional_int(
            common_settings.get("training_plateau_patience")
        ),
        training_plateau_min_delta=float(
            common_settings.get("training_plateau_min_delta", 0.001)
        ),
        training_target_accuracy=(
            None
            if common_settings.get("training_target_accuracy") is None
            else float(common_settings["training_target_accuracy"])
        ),
        validation_on_training_subset=bool(
            common_settings.get("validation_on_training_subset", False)
        ),
        evaluate_test=(
            evaluate_test
            if evaluate_test is not None
            else bool(common_settings.get("evaluate_test", True))
        ),
        length_bucketing=bool(common_settings.get("length_bucketing", False)),
        length_bucket_size_multiplier=int(
            common_settings.get("length_bucket_size_multiplier", 10)
        ),
        **optional_model_settings,
    )


def run_config(
    settings_path: str | Path,
    run_multiple_seeds: MultiSeedRunner,
    dataset_path: str | Path | None = None,
    results_dir: str | Path | None = None,
    selected_models: tuple[str, ...] | None = None,
    training_data_fraction: float | None = None,
    epochs_override: int | None = None,
    early_stopping_patience: int | None = None,
    evaluate_test: bool | None = None,
    seeds_override: tuple[int, ...] | None = None,
) -> dict[str, object] | dict[str, dict[str, object]]:
    """Run a single-model or parameter-budget JSON configuration."""
    settings_path = Path(settings_path)
    settings = _load_settings(settings_path)

    # CLI-Werte überschreiben die im JSON gespeicherten Pfade. Dadurch kann
    # dieselbe Konfiguration beispielsweise auf einem anderen Dataset laufen.
    effective_dataset_path = dataset_path or settings.get("dataset_path")
    effective_results_dir = results_dir or settings.get("results_dir")
    if effective_dataset_path is None:
        raise ValueError(f"No dataset_path configured in {settings_path}")
    if effective_results_dir is None:
        raise ValueError(f"No results_dir configured in {settings_path}")

    fraction = (
        float(training_data_fraction)
        if training_data_fraction is not None
        else float(settings.get("training_data_fraction", 1.0))
    )

    # Ein model_name auf oberster Ebene kennzeichnet eine Einzelmodell-Datei.
    if "model_name" in settings:
        return _run_model_settings(
            model_settings=settings,
            common_settings=settings,
            run_multiple_seeds=run_multiple_seeds,
            dataset_path=effective_dataset_path,
            results_dir=effective_results_dir,
            training_data_fraction=fraction,
            epochs_override=epochs_override,
            early_stopping_patience=early_stopping_patience,
            evaluate_test=evaluate_test,
            seeds_override=seeds_override,
        )

    # Eine models-Liste kennzeichnet einen gemeinsamen Parametervergleich.
    configured_models = settings.get("models")
    if not isinstance(configured_models, list):
        raise ValueError(
            f"Settings must contain either model_name or models: {settings_path}"
        )
    model_names = {str(model["model_name"]) for model in configured_models}
    if selected_models is not None:
        unknown_models = set(selected_models) - model_names
        if unknown_models:
            raise ValueError(
                "Requested models are not in the settings file: "
                + ", ".join(sorted(unknown_models))
            )

    target = int(settings["target_parameters"])
    tolerance = float(settings["tolerance_fraction"])
    lower_bound = target * (1.0 - tolerance)
    upper_bound = target * (1.0 + tolerance)
    aggregates = {}

    for model_settings in configured_models:
        model_name = str(model_settings["model_name"])
        if selected_models is not None and model_name not in selected_models:
            continue
        # Vor dem Lauf prüfen wir die geplante Vergleichbarkeit. Nach dem Lauf
        # wird zusätzlich kontrolliert, ob sich die Modellarchitektur verändert hat.
        expected_parameters = int(model_settings["trainable_parameters"])
        if not lower_bound <= expected_parameters <= upper_bound:
            raise ValueError(
                f"{model_name} has {expected_parameters} parameters, outside "
                f"the allowed range [{lower_bound:.0f}, {upper_bound:.0f}]"
            )

        summary = _run_model_settings(
            model_settings=model_settings,
            common_settings=settings,
            run_multiple_seeds=run_multiple_seeds,
            dataset_path=effective_dataset_path,
            results_dir=Path(effective_results_dir) / model_name,
            training_data_fraction=fraction,
            epochs_override=epochs_override,
            early_stopping_patience=early_stopping_patience,
            evaluate_test=evaluate_test,
            seeds_override=seeds_override,
        )
        actual_parameters = int(summary["trainable_parameters"])
        if actual_parameters != expected_parameters:
            raise RuntimeError(
                f"Parameter count changed for {model_name}: expected "
                f"{expected_parameters}, got {actual_parameters}"
            )
        aggregates[model_name] = summary

    return aggregates


def run_config_set(
    settings_paths: Iterable[str | Path],
    run_multiple_seeds: MultiSeedRunner,
    dataset_path: str | Path,
    results_dir: str | Path,
    training_data_fraction: float = 1.0,
    epochs_override: int | None = None,
    early_stopping_patience: int | None = None,
    evaluate_test: bool | None = None,
) -> dict[str, dict[str, object]]:
    """Run several single-model configurations on one dataset."""
    # Finale Modellvergleiche sollen garantiert dasselbe Dataset verwenden;
    # daher überschreibt dieser Einstiegspunkt die Dataset-Pfade der Einzeldateien.
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    aggregates = {}
    for settings_path in settings_paths:
        settings = _load_settings(settings_path)
        if "model_name" not in settings:
            raise ValueError(f"Expected a single-model config: {settings_path}")
        model_name = str(settings["model_name"])
        print(f"\n{'=' * 72}")
        print(f"Training {model_name} using {settings_path}")
        print(f"{'=' * 72}")
        result = run_config(
            settings_path=settings_path,
            run_multiple_seeds=run_multiple_seeds,
            dataset_path=dataset_path,
            results_dir=Path(results_dir) / model_name,
            training_data_fraction=training_data_fraction,
            epochs_override=epochs_override,
            early_stopping_patience=early_stopping_patience,
            evaluate_test=evaluate_test,
        )
        if "model_name" not in result:
            raise RuntimeError(f"Unexpected aggregate format: {settings_path}")
        aggregates[model_name] = result
    return aggregates
