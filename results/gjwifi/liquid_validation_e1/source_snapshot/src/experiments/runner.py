from pathlib import Path
import csv
import copy
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from src.models import (
    AutoNCPCfCClassifier,
    CfCClassifier,
    CNNLSTMClassifier,
    GRUClassifier,
    LTCClassifier,
    LiquidTimeConstantClassifier,
    LSTMClassifier,
)
from src.experiments.splitting import make_split_indices, subsample_train_indices
from src.training import FocalLoss, LengthBucketBatchSampler, evaluate, train_one_epoch


@dataclass(frozen=True)
class ExperimentDatasetBundle:
    """Dataset plus the metadata and splits required by the shared runner."""

    dataset: Dataset
    labels: np.ndarray
    train_indices: np.ndarray
    validation_indices: np.ndarray
    test_indices: np.ndarray
    dataset_variant: str
    split_strategy: str
    input_size: int
    num_classes: int
    # Optionale Laengen erlauben paddingarme Batches bei variablen Sequenzen.
    sequence_lengths: np.ndarray | None = None
    # Datensaetze mit bereits gleich langen Samples koennen None verwenden.
    # EHUNAM injiziert hier seine Padding-Funktion fuer variable Framezahlen.
    collate_fn: Callable | None = None
    metadata: dict[str, object] = field(default_factory=dict)


DatasetLoader = Callable[[str | Path, int], ExperimentDatasetBundle]
ModelFactory = Callable[..., nn.Module]


def build_temporal_model(
    *,
    model_name: str,
    input_size: int,
    num_classes: int,
    hidden_size: int,
    num_layers: int,
    activation: str,
    wiring_sparsity_level: float,
    ode_unfolds: int,
    cnn_channels: int,
    cnn_kernel_size: int,
    cfc_backbone_units: int,
    cfc_backbone_layers: int,
    temporal_dropout: float = 0.0,
    lstm_aggregation: str = "last",
    lstm_classifier_hidden_size: int | None = None,
    lstm_classifier_dropout: float = 0.0,
    lstm_bidirectional: bool = False,
) -> nn.Module:
    """Build one of the temporal classifiers supported by the shared runner."""
    if model_name == "cfc":
        return CfCClassifier(
            input_size=input_size,
            hidden_size=hidden_size,
            num_classes=num_classes,
            num_layers=num_layers,
            activation=activation,
            backbone_units=cfc_backbone_units,
            backbone_layers=cfc_backbone_layers,
            aggregation=lstm_aggregation,
            classifier_hidden_size=lstm_classifier_hidden_size,
            classifier_dropout=lstm_classifier_dropout,
        )
    if model_name == "cfc_autoncp":
        return AutoNCPCfCClassifier(
            input_size=input_size,
            hidden_size=hidden_size,
            num_classes=num_classes,
            sparsity_level=wiring_sparsity_level,
        )
    if model_name == "gru":
        return GRUClassifier(
            input_size=input_size,
            hidden_size=hidden_size,
            num_classes=num_classes,
            num_layers=num_layers,
            activation="gru_internal",
        )
    if model_name == "lstm":
        return LSTMClassifier(
            input_size=input_size,
            hidden_size=hidden_size,
            num_classes=num_classes,
            num_layers=num_layers,
            dropout=temporal_dropout,
            activation="lstm_internal",
            aggregation=lstm_aggregation,
            classifier_hidden_size=lstm_classifier_hidden_size,
            classifier_dropout=lstm_classifier_dropout,
            bidirectional=lstm_bidirectional,
        )
    if model_name == "cnn_lstm":
        return CNNLSTMClassifier(
            input_size=input_size,
            cnn_channels=cnn_channels,
            kernel_size=cnn_kernel_size,
            hidden_size=hidden_size,
            num_classes=num_classes,
            num_layers=num_layers,
            activation=activation,
        )
    if model_name == "ltc":
        return LTCClassifier(
            input_size=input_size,
            hidden_size=hidden_size,
            num_classes=num_classes,
            num_layers=num_layers,
            ode_unfolds=ode_unfolds,
        )
    if model_name == "lnn":
        return LiquidTimeConstantClassifier(
            input_size=input_size,
            hidden_size=hidden_size,
            num_classes=num_classes,
            num_layers=num_layers,
            activation=activation,
        )
    raise ValueError(
        "model_name must be 'cfc', 'cfc_autoncp', 'cnn_lstm', 'gru', "
        "'lstm', 'ltc', or 'lnn'"
    )


def make_random_split_bundle(
    dataset: Dataset,
    labels: np.ndarray,
    dataset_path: str | Path,
    seed: int,
    input_size: int,
    num_classes: int,
    dataset_variant: str | None = None,
    metadata: dict[str, object] | None = None,
    sequence_lengths: np.ndarray | None = None,
) -> ExperimentDatasetBundle:
    """Create the standard random train/validation/test split for a dataset."""
    # Dataset-Adapter ohne fachlich vorgegebene Gruppen- oder Personen-Splits
    # können auf dieselbe reproduzierbare Standardaufteilung zurückgreifen.
    train_indices, validation_indices, test_indices = make_split_indices(
        len(dataset),
        seed=seed,
    )
    return ExperimentDatasetBundle(
        dataset=dataset,
        labels=np.asarray(labels),
        train_indices=train_indices,
        validation_indices=validation_indices,
        test_indices=test_indices,
        dataset_variant=dataset_variant or Path(dataset_path).stem,
        split_strategy="random_split_per_seed",
        input_size=input_size,
        num_classes=num_classes,
        sequence_lengths=sequence_lengths,
        metadata=metadata or {},
    )


def run_experiment(
    model_name: str = "cfc",
    dataset_path: str | Path | None = None,
    results_dir: str | Path | None = None,
    batch_size: int = 32,
    epochs: int = 20,
    learning_rate: float = 1e-4,
    hidden_size: int = 64,
    num_layers: int = 1,
    activation: str = "tanh",
    wiring_sparsity_level: float = 0.2,
    ode_unfolds: int = 6,
    cnn_channels: int = 32,
    cnn_kernel_size: int = 3,
    cfc_backbone_units: int = 128,
    cfc_backbone_layers: int = 1,
    temporal_dropout: float = 0.0,
    lstm_aggregation: str = "last",
    lstm_classifier_hidden_size: int | None = None,
    lstm_classifier_dropout: float = 0.0,
    lstm_bidirectional: bool = False,
    loss_name: str = "cross_entropy",
    focal_gamma: float = 2.0,
    weight_decay: float = 0.0,
    lr_scheduler: str = "none",
    lr_scheduler_factor: float = 0.5,
    lr_scheduler_patience: int = 4,
    min_learning_rate: float = 1e-5,
    lr_scheduler_t_max: int | None = None,
    seed: int = 42,
    training_data_fraction: float = 1.0,
    early_stopping_patience: int | None = None,
    training_plateau_patience: int | None = None,
    training_plateau_min_delta: float = 0.001,
    training_target_accuracy: float | None = None,
    validation_on_training_subset: bool = False,
    evaluate_test: bool = True,
    length_bucketing: bool = False,
    length_bucket_size_multiplier: int = 10,
    *,
    dataset_loader: DatasetLoader,
    model_factory: ModelFactory = build_temporal_model,
) -> dict[str, object]:
    if dataset_path is None:
        raise ValueError("dataset_path must be provided")
    if results_dir is None:
        raise ValueError("results_dir must be provided")
    if early_stopping_patience is not None and early_stopping_patience <= 0:
        raise ValueError("early_stopping_patience must be positive or None")
    if training_plateau_patience is not None and training_plateau_patience <= 0:
        raise ValueError("training_plateau_patience must be positive or None")
    if training_plateau_min_delta < 0.0:
        raise ValueError("training_plateau_min_delta must be non-negative")
    if training_target_accuracy is not None and not 0.0 < training_target_accuracy <= 1.0:
        raise ValueError("training_target_accuracy must be in (0, 1]")
    if length_bucket_size_multiplier <= 0:
        raise ValueError("length_bucket_size_multiplier must be positive")
    if not 0.0 <= temporal_dropout < 1.0:
        raise ValueError("temporal_dropout must be in [0, 1)")
    if not 0.0 <= lstm_classifier_dropout < 1.0:
        raise ValueError("lstm_classifier_dropout must be in [0, 1)")
    if loss_name not in (
        "cross_entropy",
        "weighted_cross_entropy",
        "sqrt_weighted_cross_entropy",
        "focal",
    ):
        raise ValueError(
            "loss_name must be 'cross_entropy', 'weighted_cross_entropy', "
            "'sqrt_weighted_cross_entropy', or 'focal'"
        )
    if focal_gamma < 0.0:
        raise ValueError("focal_gamma must be non-negative")
    if weight_decay < 0.0:
        raise ValueError("weight_decay must be non-negative")
    if lr_scheduler not in ("none", "reduce_on_plateau", "cosine_annealing"):
        raise ValueError(
            "lr_scheduler must be 'none', 'reduce_on_plateau', or "
            "'cosine_annealing'"
        )
    if not 0.0 < lr_scheduler_factor < 1.0:
        raise ValueError("lr_scheduler_factor must be in (0, 1)")
    if lr_scheduler_patience < 0:
        raise ValueError("lr_scheduler_patience must be non-negative")
    if min_learning_rate < 0.0:
        raise ValueError("min_learning_rate must be non-negative")
    if lr_scheduler_t_max is not None and lr_scheduler_t_max <= 0:
        raise ValueError("lr_scheduler_t_max must be positive or None")

    # torch.manual_seed kontrolliert u.a. die zufaellige Initialisierung
    # der Modellgewichte. Dadurch sind einzelne Laeufe besser reproduzierbar.
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Jeder Lauf bekommt eine eigene ID, damit Ergebnisse verschiedener
    # Modelle, Seeds und Zeitpunkte nicht ueberschrieben werden.
    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)
    fraction_label = (
        f"_train{round(training_data_fraction * 100)}pct"
        if training_data_fraction < 1.0
        else ""
    )
    run_id = (
        f"{model_name}{fraction_label}_seed{seed}_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )

    # Der Runner kennt kein konkretes Dateiformat. Der Adapter liefert sowohl
    # das PyTorch-Dataset als auch die datensatzspezifischen Splits und Dimensionen.
    dataset_bundle = dataset_loader(dataset_path, seed)
    full_dataset = dataset_bundle.dataset
    labels = np.asarray(dataset_bundle.labels)
    if labels.shape != (len(full_dataset),):
        raise ValueError("Dataset labels must contain one entry per sample")

    train_idx = np.asarray(dataset_bundle.train_indices, dtype=int)
    val_idx = np.asarray(dataset_bundle.validation_indices, dtype=int)
    test_idx = np.asarray(dataset_bundle.test_indices, dtype=int)
    dataset_variant = dataset_bundle.dataset_variant
    split_strategy = dataset_bundle.split_strategy
    dataset_noise_std = dataset_bundle.metadata.get("noise_std")
    # input_size und num_classes kommen bewusst aus dem Dataset. Damit werden
    # nicht versehentlich die Toy-Standardwerte der Modellklassen übernommen.
    input_size = dataset_bundle.input_size
    num_classes = dataset_bundle.num_classes
    if input_size <= 0 or num_classes <= 1:
        raise ValueError("input_size must be positive and num_classes must exceed one")

    full_train_size = len(train_idx)
    train_idx = subsample_train_indices(
        train_indices=train_idx,
        labels=labels,
        fraction=training_data_fraction,
        seed=seed,
    )
    if validation_on_training_subset:
        # Bei einer Memorization-Diagnose dient die zweite Auswertung nur als
        # exakte Messung auf dem kleinen Trainingssubset. Das vollständige
        # Validierungsset würde die Laufzeit dominieren, ohne die Frage zu
        # beantworten, ob das Modell die ausgewählten Beispiele lernen kann.
        val_idx = train_idx.copy()
    if model_name == "gru_interpolated":
        raise ValueError(
            "model_name='gru_interpolated' was removed. "
            "Use model_name='gru' with an interpolated dataset instead."
        )

    sequence_lengths = dataset_bundle.sequence_lengths
    if length_bucketing:
        if sequence_lengths is None:
            raise ValueError(
                "length_bucketing requires sequence_lengths from the dataset loader"
            )
        sequence_lengths = np.asarray(sequence_lengths, dtype=np.int64)
        if sequence_lengths.shape != (len(full_dataset),):
            raise ValueError(
                "sequence_lengths must contain one entry per dataset sample"
            )

    def make_loader(indices: np.ndarray, *, shuffle: bool) -> DataLoader:
        subset = Subset(full_dataset, indices.tolist())
        if not length_bucketing:
            return DataLoader(
                subset,
                batch_size=batch_size,
                shuffle=shuffle,
                collate_fn=dataset_bundle.collate_fn,
            )
        sampler = LengthBucketBatchSampler(
            sequence_lengths[indices],  # type: ignore[index]
            batch_size,
            shuffle=shuffle,
            seed=seed,
            bucket_size_multiplier=length_bucket_size_multiplier,
        )
        return DataLoader(
            subset,
            batch_sampler=sampler,
            collate_fn=dataset_bundle.collate_fn,
        )

    # Subset funktioniert mit jedem PyTorch-Dataset. Der gemeinsame Runner muss
    # deshalb keinen datensatzspezifischen Konstruktor mit indices kennen.
    train_loader = make_loader(train_idx, shuffle=True)
    val_loader = make_loader(val_idx, shuffle=False)
    test_loader = None
    if evaluate_test:
        test_loader = make_loader(test_idx, shuffle=False)

    # Der datensatzspezifische Einstieg darf den Modellaufbau erweitern. EHUNAM
    # setzt hier beispielsweise seinen Frame-Encoder vor dasselbe Zeitmodell.
    model = model_factory(
        model_name=model_name,
        input_size=input_size,
        num_classes=num_classes,
        hidden_size=hidden_size,
        num_layers=num_layers,
        activation=activation,
        wiring_sparsity_level=wiring_sparsity_level,
        ode_unfolds=ode_unfolds,
        cnn_channels=cnn_channels,
        cnn_kernel_size=cnn_kernel_size,
        cfc_backbone_units=cfc_backbone_units,
        cfc_backbone_layers=cfc_backbone_layers,
        temporal_dropout=temporal_dropout,
        lstm_aggregation=lstm_aggregation,
        lstm_classifier_hidden_size=lstm_classifier_hidden_size,
        lstm_classifier_dropout=lstm_classifier_dropout,
        lstm_bidirectional=lstm_bidirectional,
    )
    stored_activation = {
        "cfc_autoncp": "autoncp_wiring",
        "gru": "gru_internal",
        "lstm": "lstm_internal",
        "ltc": "ltc_internal",
    }.get(model_name, activation)

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    model = model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = None
    if lr_scheduler == "reduce_on_plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=lr_scheduler_factor,
            patience=lr_scheduler_patience,
            min_lr=min_learning_rate,
        )
    elif lr_scheduler == "cosine_annealing":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=lr_scheduler_t_max or epochs,
            eta_min=min_learning_rate,
        )
    loss_fn: nn.Module
    class_weights: torch.Tensor | None = None
    if loss_name == "focal":
        loss_fn = FocalLoss(gamma=focal_gamma)
    elif loss_name in ("weighted_cross_entropy", "sqrt_weighted_cross_entropy"):
        class_counts = np.bincount(labels[train_idx], minlength=num_classes)
        if np.any(class_counts == 0):
            raise ValueError(
                f"{loss_name} requires every class in the training split"
            )
        # Inverse Häufigkeit, auf einen mittleren gewichteten Beitrag von eins
        # normiert. Ausschließlich der Trainingssplit bestimmt die Gewichte.
        weights = len(train_idx) / (num_classes * class_counts)
        if loss_name == "sqrt_weighted_cross_entropy":
            # Das Klassenungleichgewicht schwächer als bei der vollständigen
            # inversen Häufigkeitsgewichtung ausgleichen.
            weights = np.sqrt(weights)
        class_weights = torch.as_tensor(weights, dtype=torch.float32, device=device)
        loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    else:
        loss_fn = nn.CrossEntropyLoss()
    history: list[dict[str, float | int]] = []
    best_epoch = 0
    best_val_accuracy = -1.0
    best_val_f1_macro = -1.0
    best_val_precision_weighted = -1.0
    best_val_recall_weighted = -1.0
    best_val_f1_weighted = -1.0
    best_val_loss = float("inf")
    best_f1_epoch = 0
    max_val_f1_macro = -1.0
    val_accuracy_at_best_f1 = -1.0
    val_loss_at_best_f1 = float("inf")
    epochs_without_loss_improvement = 0
    best_observed_train_accuracy = -1.0
    epochs_without_train_accuracy_improvement = 0

    # Wir merken uns das beste Modell nach Validation-Loss.
    # Accuracy und Macro-F1 werden weiterhin fuer die Bewertung dokumentiert.
    # So testen wir am Ende nicht automatisch die letzte Epoche,
    # sondern den besten waehrend des Trainings beobachteten Zustand.
    best_state = copy.deepcopy(model.state_dict())
    best_f1_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        set_dataset_epoch = getattr(full_dataset, "set_epoch", None)
        if set_dataset_epoch is not None:
            set_dataset_epoch(epoch - 1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_start = time.perf_counter()
        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_seconds = time.perf_counter() - epoch_start
        validation_start = time.perf_counter()
        val_metrics = evaluate(model, val_loader, loss_fn, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        validation_seconds = time.perf_counter() - validation_start
        epoch_seconds = train_seconds + validation_seconds

        if lr_scheduler == "reduce_on_plateau":
            assert scheduler is not None
            scheduler.step(float(val_metrics["loss"]))
        elif lr_scheduler == "cosine_annealing":
            assert scheduler is not None
            scheduler.step()
        current_learning_rate = float(optimizer.param_groups[0]["lr"])

        if val_metrics["loss"] < best_val_loss:
            best_epoch = epoch
            best_val_accuracy = val_metrics["accuracy"]
            best_val_f1_macro = val_metrics["f1_macro"]
            best_val_precision_weighted = val_metrics["precision_weighted"]
            best_val_recall_weighted = val_metrics["recall_weighted"]
            best_val_f1_weighted = val_metrics["f1_weighted"]
            best_val_loss = val_metrics["loss"]
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_loss_improvement = 0
        else:
            epochs_without_loss_improvement += 1

        if val_metrics["f1_macro"] > max_val_f1_macro:
            best_f1_epoch = epoch
            max_val_f1_macro = val_metrics["f1_macro"]
            val_accuracy_at_best_f1 = val_metrics["accuracy"]
            val_loss_at_best_f1 = val_metrics["loss"]
            best_f1_state = copy.deepcopy(model.state_dict())

        # Die History speichert den Lernverlauf pro Epoche und kann spaeter
        # fuer Tabellen oder Loss-/Accuracy-Plots verwendet werden.
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "train_f1_macro": train_metrics["f1_macro"],
                "train_f1_weighted": train_metrics["f1_weighted"],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_f1_macro": val_metrics["f1_macro"],
                "val_f1_weighted": val_metrics["f1_weighted"],
                "learning_rate": current_learning_rate,
                "train_seconds": train_seconds,
                "validation_seconds": validation_seconds,
                "epoch_seconds": epoch_seconds,
            }
        )

        evaluation_label = (
            "training evaluation"
            if validation_on_training_subset
            else "validation"
        )
        print(
            f"Epoch {epoch:02d} | "
            f"training loss {train_metrics['loss']:.4f}, "
            f"training acc {train_metrics['accuracy']:.3f}, "
            f"training f1 {train_metrics['f1_macro']:.3f} | "
            f"{evaluation_label} loss {val_metrics['loss']:.4f}, "
            f"{evaluation_label} acc {val_metrics['accuracy']:.3f}, "
            f"{evaluation_label} f1 {val_metrics['f1_macro']:.3f} | "
            f"lr {current_learning_rate:.6g} | "
            f"time {epoch_seconds:.1f} s"
        )

        current_train_accuracy = float(train_metrics["accuracy"])
        if (
            current_train_accuracy
            > best_observed_train_accuracy + training_plateau_min_delta
        ):
            best_observed_train_accuracy = current_train_accuracy
            epochs_without_train_accuracy_improvement = 0
        else:
            epochs_without_train_accuracy_improvement += 1

        if (
            training_target_accuracy is not None
            and current_train_accuracy >= training_target_accuracy
        ):
            print(
                f"Training target reached after epoch {epoch}: accuracy "
                f"{current_train_accuracy:.3f} >= {training_target_accuracy:.3f}."
            )
            break

        if (
            training_plateau_patience is not None
            and epochs_without_train_accuracy_improvement
            >= training_plateau_patience
        ):
            print(
                f"Training plateau after epoch {epoch}: accuracy did not improve "
                f"by more than {training_plateau_min_delta:.4f} for "
                f"{training_plateau_patience} epochs."
            )
            break

        if (
            early_stopping_patience is not None
            and epochs_without_loss_improvement >= early_stopping_patience
        ):
            print(
                f"Early stopping after epoch {epoch}: validation loss did not "
                f"improve for {early_stopping_patience} epochs."
            )
            break

    # Overfit-Diagnosen bewerten zusaetzlich den tatsaechlichen letzten
    # Modellzustand auf den Trainingsdaten, bevor der Validation-Checkpoint
    # fuer die regulaere Auswertung wiederhergestellt wird.
    diagnostic_final_train_metrics = None
    final_state = None
    if (
        training_plateau_patience is not None
        or training_target_accuracy is not None
    ):
        diagnostic_final_train_metrics = evaluate(
            model,
            train_loader,
            loss_fn,
            device,
        )
        final_state = copy.deepcopy(model.state_dict())
        print(
            "Final diagnostic train | "
            f"loss {diagnostic_final_train_metrics['loss']:.4f}, "
            f"accuracy {diagnostic_final_train_metrics['accuracy']:.3f}, "
            f"macro f1 {diagnostic_final_train_metrics['f1_macro']:.3f}"
        )

    # Fuer die finale Testauswertung wird der beste Validation-Checkpoint
    # wiederhergestellt. Das Testset bleibt bis zu diesem Punkt unberuehrt.
    best_history = history[best_epoch - 1]
    train_accuracy_at_best_epoch = float(best_history["train_accuracy"])
    train_f1_at_best_epoch = float(best_history["train_f1_macro"])
    max_train_accuracy = max(float(row["train_accuracy"]) for row in history)
    final_train_accuracy = float(history[-1]["train_accuracy"])
    model.load_state_dict(best_state)
    evaluation_label = (
        "training evaluation"
        if validation_on_training_subset
        else "validation"
    )
    print(
        f"Selected checkpoint at epoch {best_epoch:02d} | "
        f"training acc {train_accuracy_at_best_epoch:.3f}, "
        f"training f1 {train_f1_at_best_epoch:.3f} | "
        f"{evaluation_label} loss {best_val_loss:.4f}, "
        f"{evaluation_label} acc {best_val_accuracy:.3f}, "
        f"{evaluation_label} f1 {best_val_f1_macro:.3f}"
    )
    best_checkpoint_train_metrics = evaluate(
        model,
        train_loader,
        loss_fn,
        device,
    )
    print(
        "Selected checkpoint train | "
        f"loss {best_checkpoint_train_metrics['loss']:.4f}, "
        f"accuracy {best_checkpoint_train_metrics['accuracy']:.3f}, "
        f"macro f1 {best_checkpoint_train_metrics['f1_macro']:.3f}"
    )

    best_f1_history = history[best_f1_epoch - 1]
    model.load_state_dict(best_f1_state)
    best_f1_checkpoint_train_metrics = evaluate(
        model,
        train_loader,
        loss_fn,
        device,
    )
    print(
        f"Best macro-F1 epoch {best_f1_epoch:02d} | "
        f"train acc {best_f1_checkpoint_train_metrics['accuracy']:.3f}, "
        f"train f1 {best_f1_checkpoint_train_metrics['f1_macro']:.3f} | "
        f"{evaluation_label} loss {val_loss_at_best_f1:.4f}, "
        f"{evaluation_label} acc {val_accuracy_at_best_f1:.3f}, "
        f"{evaluation_label} f1 {max_val_f1_macro:.3f}"
    )

    # Die bisherige Testmethodik bleibt kompatibel: Fuer die Testauswertung
    # wird weiterhin der loss-basierte Checkpoint verwendet. Der zusaetzliche
    # Macro-F1-Checkpoint kann separat analysiert und spaeter bewusst als
    # Auswahlregel aktiviert werden.
    model.load_state_dict(best_state)
    test_metrics = None
    if test_loader is not None:
        test_metrics = evaluate(model, test_loader, loss_fn, device)
        print(
            f"Test | loss {test_metrics['loss']:.4f}, "
            f"accuracy {test_metrics['accuracy']:.3f}, "
            f"macro f1 {test_metrics['f1_macro']:.3f}"
            f", weighted f1 {test_metrics['f1_weighted']:.3f}"
        )
    else:
        print("Test evaluation skipped for this model-selection run.")

    history_path = results_path / f"{run_id}_history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    # Der Checkpoint erlaubt es, genau das ausgewaehlte Modell spaeter
    # erneut zu laden oder genauer zu analysieren.
    checkpoint_path = results_path / f"{run_id}_best_model.pt"
    torch.save(best_state, checkpoint_path)
    best_f1_checkpoint_path = results_path / f"{run_id}_best_f1_model.pt"
    torch.save(best_f1_state, best_f1_checkpoint_path)
    final_checkpoint_path = None
    if final_state is not None:
        final_checkpoint_path = results_path / f"{run_id}_final_model.pt"
        torch.save(final_state, final_checkpoint_path)

    summary = {
        "run_id": run_id,
        "model_name": model_name,
        "dataset_path": str(dataset_path),
        "dataset_variant": dataset_variant,
        "dataset_noise_std": dataset_noise_std,
        "dataset_metadata": dataset_bundle.metadata,
        "model_metadata": getattr(model, "experiment_metadata", {}),
        "input_size": input_size,
        "num_classes": num_classes,
        "device": str(device),
        "seed": seed,
        "batch_size": batch_size,
        "length_bucketing": length_bucketing,
        "length_bucket_size_multiplier": length_bucket_size_multiplier
        if length_bucketing
        else None,
        "epochs": epochs,
        "epochs_completed": len(history),
        "training_elapsed_seconds": float(
            sum(float(row["epoch_seconds"]) for row in history)
        ),
        "epoch_seconds_mean": float(
            np.mean([float(row["epoch_seconds"]) for row in history])
        ),
        "early_stopping_patience": early_stopping_patience,
        "training_plateau_patience": training_plateau_patience,
        "training_plateau_min_delta": training_plateau_min_delta,
        "training_target_accuracy": training_target_accuracy,
        "validation_on_training_subset": validation_on_training_subset,
        "evaluate_test": evaluate_test,
        "selection_metric": (
            "train_eval_loss" if validation_on_training_subset else "val_loss"
        ),
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "lr_scheduler": lr_scheduler,
        "lr_scheduler_factor": lr_scheduler_factor,
        "lr_scheduler_patience": lr_scheduler_patience,
        "min_learning_rate": min_learning_rate,
        "lr_scheduler_t_max": lr_scheduler_t_max,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "temporal_dropout": temporal_dropout if model_name == "lstm" else None,
        "lstm_aggregation": lstm_aggregation
        if model_name in ("lstm", "cfc")
        else None,
        "lstm_classifier_hidden_size": lstm_classifier_hidden_size
        if model_name in ("lstm", "cfc")
        else None,
        "lstm_classifier_dropout": lstm_classifier_dropout
        if model_name in ("lstm", "cfc")
        else None,
        "lstm_bidirectional": lstm_bidirectional
        if model_name == "lstm"
        else None,
        "loss_name": loss_name,
        "focal_gamma": focal_gamma if loss_name == "focal" else None,
        "class_weights": (
            class_weights.detach().cpu().tolist()
            if class_weights is not None
            else None
        ),
        "trainable_parameters": trainable_parameters,
        "activation": stored_activation,
        "ode_unfolds": ode_unfolds if model_name == "ltc" else None,
        "cnn_channels": cnn_channels if model_name == "cnn_lstm" else None,
        "cnn_kernel_size": cnn_kernel_size
        if model_name == "cnn_lstm"
        else None,
        "cfc_backbone_units": cfc_backbone_units
        if model_name == "cfc"
        else None,
        "cfc_backbone_layers": cfc_backbone_layers
        if model_name == "cfc"
        else None,
        "wiring_sparsity_level": wiring_sparsity_level
        if model_name == "cfc_autoncp"
        else None,
        "training_data_fraction": training_data_fraction,
        "split_strategy": split_strategy,
        "n_samples": len(full_dataset),
        "full_train_size": full_train_size,
        "split_sizes": {
            "train": len(train_idx),
            "val": len(val_idx),
            "test": len(test_idx),
        },
        "best_epoch": best_epoch,
        "train_accuracy_at_best_epoch": train_accuracy_at_best_epoch,
        "train_f1_macro_at_best_epoch": train_f1_at_best_epoch,
        "max_train_accuracy": max_train_accuracy,
        "final_train_accuracy": final_train_accuracy,
        "best_checkpoint_train_loss": best_checkpoint_train_metrics["loss"],
        "best_checkpoint_train_accuracy": best_checkpoint_train_metrics[
            "accuracy"
        ],
        "best_checkpoint_train_f1_macro": best_checkpoint_train_metrics[
            "f1_macro"
        ],
        "diagnostic_final_train_loss": diagnostic_final_train_metrics["loss"]
        if diagnostic_final_train_metrics is not None
        else None,
        "diagnostic_final_train_accuracy": diagnostic_final_train_metrics[
            "accuracy"
        ]
        if diagnostic_final_train_metrics is not None
        else None,
        "diagnostic_final_train_f1_macro": diagnostic_final_train_metrics[
            "f1_macro"
        ]
        if diagnostic_final_train_metrics is not None
        else None,
        "best_val_loss": best_val_loss,
        "best_val_accuracy": best_val_accuracy,
        "best_val_f1_macro": best_val_f1_macro,
        "best_val_precision_weighted": best_val_precision_weighted,
        "best_val_recall_weighted": best_val_recall_weighted,
        "best_val_f1_weighted": best_val_f1_weighted,
        # Eindeutige Namen fuer neue Auswertungen. Die best_val-Felder bleiben
        # fuer vorhandene Ergebnisdateien und Analyseskripte kompatibel.
        "validation_loss_at_selected_checkpoint": best_val_loss,
        "validation_accuracy_at_selected_checkpoint": best_val_accuracy,
        "validation_f1_macro_at_selected_checkpoint": best_val_f1_macro,
        "checkpoint_selection_metric": "validation_loss",
        "best_f1_epoch": best_f1_epoch,
        "max_val_f1_macro": max_val_f1_macro,
        "val_accuracy_at_best_f1": val_accuracy_at_best_f1,
        "val_loss_at_best_f1": val_loss_at_best_f1,
        "train_accuracy_at_best_f1_epoch": float(
            best_f1_history["train_accuracy"]
        ),
        "train_f1_macro_at_best_f1_epoch": float(
            best_f1_history["train_f1_macro"]
        ),
        "best_f1_checkpoint_train_loss": best_f1_checkpoint_train_metrics[
            "loss"
        ],
        "best_f1_checkpoint_train_accuracy": best_f1_checkpoint_train_metrics[
            "accuracy"
        ],
        "best_f1_checkpoint_train_f1_macro": best_f1_checkpoint_train_metrics[
            "f1_macro"
        ],
        "test_loss": test_metrics["loss"] if test_metrics is not None else None,
        "test_accuracy": test_metrics["accuracy"]
        if test_metrics is not None
        else None,
        "test_f1_macro": test_metrics["f1_macro"]
        if test_metrics is not None
        else None,
        "test_precision_weighted": test_metrics["precision_weighted"]
        if test_metrics is not None
        else None,
        "test_recall_weighted": test_metrics["recall_weighted"]
        if test_metrics is not None
        else None,
        "test_f1_weighted": test_metrics["f1_weighted"]
        if test_metrics is not None
        else None,
        "checkpoint_path": str(checkpoint_path),
        "best_f1_checkpoint_path": str(best_f1_checkpoint_path),
        "final_checkpoint_path": str(final_checkpoint_path)
        if final_checkpoint_path is not None
        else None,
    }

    summary_path = results_path / f"{run_id}_summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(f"History saved to: {history_path}")
    print(f"Summary saved to: {summary_path}")
    print(f"Best model saved to: {checkpoint_path}")
    print(f"Best macro-F1 model saved to: {best_f1_checkpoint_path}")
    return summary


def run_multiple_seeds(
    seeds: tuple[int, ...] = (1, 2, 3, 4, 5),
    model_name: str = "cfc",
    dataset_path: str | Path | None = None,
    results_dir: str | Path | None = None,
    batch_size: int = 32,
    epochs: int = 20,
    learning_rate: float = 1e-4,
    hidden_size: int = 64,
    num_layers: int = 1,
    activation: str = "tanh",
    wiring_sparsity_level: float = 0.2,
    ode_unfolds: int = 6,
    cnn_channels: int = 32,
    cnn_kernel_size: int = 3,
    cfc_backbone_units: int = 128,
    cfc_backbone_layers: int = 1,
    temporal_dropout: float = 0.0,
    lstm_aggregation: str = "last",
    lstm_classifier_hidden_size: int | None = None,
    lstm_classifier_dropout: float = 0.0,
    lstm_bidirectional: bool = False,
    loss_name: str = "cross_entropy",
    focal_gamma: float = 2.0,
    weight_decay: float = 0.0,
    lr_scheduler: str = "none",
    lr_scheduler_factor: float = 0.5,
    lr_scheduler_patience: int = 4,
    min_learning_rate: float = 1e-5,
    lr_scheduler_t_max: int | None = None,
    training_data_fraction: float = 1.0,
    early_stopping_patience: int | None = None,
    training_plateau_patience: int | None = None,
    training_plateau_min_delta: float = 0.001,
    training_target_accuracy: float | None = None,
    validation_on_training_subset: bool = False,
    evaluate_test: bool = True,
    length_bucketing: bool = False,
    length_bucket_size_multiplier: int = 10,
    *,
    dataset_loader: DatasetLoader,
    model_factory: ModelFactory = build_temporal_model,
) -> dict[str, object]:
    """Run the same experiment with several random seeds and summarize results."""
    if dataset_path is None:
        raise ValueError("dataset_path must be provided")
    if results_dir is None:
        raise ValueError("results_dir must be provided")
    if not seeds:
        raise ValueError("seeds must contain at least one value")
    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)
    fraction_label = (
        f"_train{round(training_data_fraction * 100)}pct"
        if training_data_fraction < 1.0
        else ""
    )
    group_id = (
        f"{model_name}{fraction_label}_seeds_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    summaries = []

    # Mehrere Seeds pruefen, ob das Ergebnis stabil ist oder stark von
    # einer einzelnen zufaelligen Initialisierung/Aufteilung abhaengt.
    for seed in seeds:
        print(f"\nRunning {model_name} with seed {seed}")
        summary = run_experiment(
            model_name=model_name,
            dataset_path=dataset_path,
            results_dir=results_path,
            batch_size=batch_size,
            epochs=epochs,
            learning_rate=learning_rate,
            hidden_size=hidden_size,
            num_layers=num_layers,
            activation=activation,
            wiring_sparsity_level=wiring_sparsity_level,
            ode_unfolds=ode_unfolds,
            cnn_channels=cnn_channels,
            cnn_kernel_size=cnn_kernel_size,
            cfc_backbone_units=cfc_backbone_units,
            cfc_backbone_layers=cfc_backbone_layers,
            temporal_dropout=temporal_dropout,
            lstm_aggregation=lstm_aggregation,
            lstm_classifier_hidden_size=lstm_classifier_hidden_size,
            lstm_classifier_dropout=lstm_classifier_dropout,
            lstm_bidirectional=lstm_bidirectional,
            loss_name=loss_name,
            focal_gamma=focal_gamma,
            weight_decay=weight_decay,
            lr_scheduler=lr_scheduler,
            lr_scheduler_factor=lr_scheduler_factor,
            lr_scheduler_patience=lr_scheduler_patience,
            min_learning_rate=min_learning_rate,
            lr_scheduler_t_max=lr_scheduler_t_max,
            seed=seed,
            training_data_fraction=training_data_fraction,
            early_stopping_patience=early_stopping_patience,
            training_plateau_patience=training_plateau_patience,
            training_plateau_min_delta=training_plateau_min_delta,
            training_target_accuracy=training_target_accuracy,
            validation_on_training_subset=validation_on_training_subset,
            evaluate_test=evaluate_test,
            length_bucketing=length_bucketing,
            length_bucket_size_multiplier=length_bucket_size_multiplier,
            dataset_loader=dataset_loader,
            model_factory=model_factory,
        )
        summaries.append(summary)

    test_accuracies = None
    test_losses = None
    test_f1_macros = None
    test_precisions_weighted = None
    test_recalls_weighted = None
    test_f1s_weighted = None
    if evaluate_test:
        test_accuracies = np.array(
            [summary["test_accuracy"] for summary in summaries],
            dtype=float,
        )
        test_losses = np.array(
            [summary["test_loss"] for summary in summaries],
            dtype=float,
        )
        test_f1_macros = np.array(
            [summary["test_f1_macro"] for summary in summaries],
            dtype=float,
        )
        test_precisions_weighted = np.array(
            [summary["test_precision_weighted"] for summary in summaries], dtype=float
        )
        test_recalls_weighted = np.array(
            [summary["test_recall_weighted"] for summary in summaries], dtype=float
        )
        test_f1s_weighted = np.array(
            [summary["test_f1_weighted"] for summary in summaries], dtype=float
        )
    best_val_accuracies = np.array(
        [summary["best_val_accuracy"] for summary in summaries],
        dtype=float,
    )
    best_val_f1_macros = np.array(
        [summary["best_val_f1_macro"] for summary in summaries],
        dtype=float,
    )
    best_val_losses = np.array(
        [summary["best_val_loss"] for summary in summaries],
        dtype=float,
    )
    max_val_f1_macros = np.array(
        [summary["max_val_f1_macro"] for summary in summaries],
        dtype=float,
    )
    best_f1_epochs = np.array(
        [summary["best_f1_epoch"] for summary in summaries],
        dtype=int,
    )
    best_epochs = np.array(
        [summary["best_epoch"] for summary in summaries],
        dtype=int,
    )
    std_delta_degrees = 1 if len(summaries) > 1 else 0

    # Mittelwert und Standardabweichung sind aussagekraeftiger als ein
    # einzelner Testwert, besonders bei kleinen synthetischen Datensaetzen.
    aggregate = {
        "group_id": group_id,
        "model_name": model_name,
        "seeds": list(seeds),
        "epochs": epochs,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "lr_scheduler": lr_scheduler,
        "lr_scheduler_factor": lr_scheduler_factor,
        "lr_scheduler_patience": lr_scheduler_patience,
        "min_learning_rate": min_learning_rate,
        "lr_scheduler_t_max": lr_scheduler_t_max,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "temporal_dropout": summaries[0].get("temporal_dropout"),
        "lstm_aggregation": summaries[0].get("lstm_aggregation"),
        "lstm_classifier_hidden_size": summaries[0].get(
            "lstm_classifier_hidden_size"
        ),
        "lstm_classifier_dropout": summaries[0].get(
            "lstm_classifier_dropout"
        ),
        "lstm_bidirectional": summaries[0].get("lstm_bidirectional"),
        "loss_name": summaries[0].get("loss_name", loss_name),
        "focal_gamma": summaries[0].get("focal_gamma"),
        "class_weights": summaries[0].get("class_weights"),
        "trainable_parameters": summaries[0]["trainable_parameters"],
        "input_size": summaries[0]["input_size"],
        "num_classes": summaries[0]["num_classes"],
        "activation": summaries[0].get("activation", activation),
        "ode_unfolds": summaries[0].get("ode_unfolds"),
        "cnn_channels": summaries[0].get("cnn_channels"),
        "cnn_kernel_size": summaries[0].get("cnn_kernel_size"),
        "cfc_backbone_units": summaries[0].get("cfc_backbone_units"),
        "cfc_backbone_layers": summaries[0].get("cfc_backbone_layers"),
        "wiring_sparsity_level": summaries[0].get("wiring_sparsity_level"),
        "training_data_fraction": training_data_fraction,
        "dataset_noise_std": summaries[0].get("dataset_noise_std"),
        "dataset_metadata": summaries[0].get("dataset_metadata", {}),
        "model_metadata": summaries[0].get("model_metadata", {}),
        "early_stopping_patience": early_stopping_patience,
        "training_plateau_patience": training_plateau_patience,
        "training_plateau_min_delta": training_plateau_min_delta,
        "training_target_accuracy": training_target_accuracy,
        "validation_on_training_subset": validation_on_training_subset,
        "evaluate_test": evaluate_test,
        "selection_metric": summaries[0].get(
            "selection_metric",
            "val_loss",
        ),
        "epochs_completed_mean": float(
            np.mean([summary["epochs_completed"] for summary in summaries])
        ),
        "train_size_mean": float(
            np.mean([summary["split_sizes"]["train"] for summary in summaries])
        ),
        "batch_size": batch_size,
        "length_bucketing": length_bucketing,
        "length_bucket_size_multiplier": length_bucket_size_multiplier
        if length_bucketing
        else None,
        "training_elapsed_seconds_mean": float(
            np.mean([summary["training_elapsed_seconds"] for summary in summaries])
        ),
        "epoch_seconds_mean": float(
            np.mean([summary["epoch_seconds_mean"] for summary in summaries])
        ),
        "test_accuracy_mean": float(test_accuracies.mean())
        if test_accuracies is not None
        else None,
        "test_accuracy_std": float(
            test_accuracies.std(ddof=std_delta_degrees)
        )
        if test_accuracies is not None
        else None,
        "test_f1_macro_mean": float(test_f1_macros.mean())
        if test_f1_macros is not None
        else None,
        "test_f1_macro_std": float(
            test_f1_macros.std(ddof=std_delta_degrees)
        )
        if test_f1_macros is not None
        else None,
        "test_precision_weighted_mean": float(test_precisions_weighted.mean())
        if test_precisions_weighted is not None else None,
        "test_precision_weighted_std": float(
            test_precisions_weighted.std(ddof=std_delta_degrees)
        ) if test_precisions_weighted is not None else None,
        "test_recall_weighted_mean": float(test_recalls_weighted.mean())
        if test_recalls_weighted is not None else None,
        "test_recall_weighted_std": float(
            test_recalls_weighted.std(ddof=std_delta_degrees)
        ) if test_recalls_weighted is not None else None,
        "test_f1_weighted_mean": float(test_f1s_weighted.mean())
        if test_f1s_weighted is not None else None,
        "test_f1_weighted_std": float(
            test_f1s_weighted.std(ddof=std_delta_degrees)
        ) if test_f1s_weighted is not None else None,
        "test_loss_mean": float(test_losses.mean())
        if test_losses is not None
        else None,
        "test_loss_std": float(test_losses.std(ddof=std_delta_degrees))
        if test_losses is not None
        else None,
        "best_val_accuracy_mean": float(best_val_accuracies.mean()),
        "best_val_accuracy_std": float(
            best_val_accuracies.std(ddof=std_delta_degrees)
        ),
        "best_val_f1_macro_mean": float(best_val_f1_macros.mean()),
        "best_val_f1_macro_std": float(
            best_val_f1_macros.std(ddof=std_delta_degrees)
        ),
        "best_val_loss_mean": float(best_val_losses.mean()),
        "best_val_loss_std": float(
            best_val_losses.std(ddof=std_delta_degrees)
        ),
        "validation_accuracy_at_selected_checkpoint_mean": float(
            best_val_accuracies.mean()
        ),
        "validation_accuracy_at_selected_checkpoint_std": float(
            best_val_accuracies.std(ddof=std_delta_degrees)
        ),
        "validation_f1_macro_at_selected_checkpoint_mean": float(
            best_val_f1_macros.mean()
        ),
        "validation_f1_macro_at_selected_checkpoint_std": float(
            best_val_f1_macros.std(ddof=std_delta_degrees)
        ),
        "validation_loss_at_selected_checkpoint_mean": float(
            best_val_losses.mean()
        ),
        "validation_loss_at_selected_checkpoint_std": float(
            best_val_losses.std(ddof=std_delta_degrees)
        ),
        "checkpoint_selection_metric": "validation_loss",
        "max_val_f1_macro_mean": float(max_val_f1_macros.mean()),
        "max_val_f1_macro_std": float(
            max_val_f1_macros.std(ddof=std_delta_degrees)
        ),
        "best_f1_epoch_median": float(np.median(best_f1_epochs)),
        "best_f1_checkpoint_train_accuracy_mean": float(
            np.mean(
                [
                    summary["best_f1_checkpoint_train_accuracy"]
                    for summary in summaries
                ]
            )
        ),
        "best_epoch_median": float(np.median(best_epochs)),
        "train_accuracy_at_best_epoch_mean": float(
            np.mean(
                [summary["train_accuracy_at_best_epoch"] for summary in summaries]
            )
        ),
        "max_train_accuracy_mean": float(
            np.mean([summary["max_train_accuracy"] for summary in summaries])
        ),
        "final_train_accuracy_mean": float(
            np.mean([summary["final_train_accuracy"] for summary in summaries])
        ),
        "best_checkpoint_train_accuracy_mean": float(
            np.mean(
                [summary["best_checkpoint_train_accuracy"] for summary in summaries]
            )
        ),
        "runs": summaries,
    }

    aggregate_json_path = results_path / f"{group_id}_summary.json"
    with aggregate_json_path.open("w", encoding="utf-8") as file:
        json.dump(aggregate, file, indent=2)

    aggregate_csv_path = results_path / f"{group_id}_runs.csv"
    with aggregate_csv_path.open("w", newline="", encoding="utf-8") as file:
        fieldnames = [
            "run_id",
            "seed",
            "num_layers",
            "temporal_dropout",
            "lstm_aggregation",
            "lstm_classifier_hidden_size",
            "lstm_classifier_dropout",
            "lstm_bidirectional",
            "weight_decay",
            "lr_scheduler",
            "trainable_parameters",
            "activation",
            "ode_unfolds",
            "cfc_backbone_units",
            "cfc_backbone_layers",
            "selection_metric",
            "training_data_fraction",
            "length_bucketing",
            "length_bucket_size_multiplier",
            "training_elapsed_seconds",
            "epoch_seconds_mean",
            "full_train_size",
            "epochs_completed",
            "best_epoch",
            "train_accuracy_at_best_epoch",
            "train_f1_macro_at_best_epoch",
            "max_train_accuracy",
            "final_train_accuracy",
            "best_checkpoint_train_loss",
            "best_checkpoint_train_accuracy",
            "best_checkpoint_train_f1_macro",
            "best_val_accuracy",
            "best_val_f1_macro",
            "best_val_loss",
            "validation_accuracy_at_selected_checkpoint",
            "validation_f1_macro_at_selected_checkpoint",
            "validation_loss_at_selected_checkpoint",
            "checkpoint_selection_metric",
            "best_f1_epoch",
            "max_val_f1_macro",
            "val_accuracy_at_best_f1",
            "val_loss_at_best_f1",
            "train_accuracy_at_best_f1_epoch",
            "best_f1_checkpoint_train_accuracy",
            "test_accuracy",
            "test_f1_macro",
            "test_loss",
            "checkpoint_path",
            "best_f1_checkpoint_path",
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            writer.writerow({field: summary[field] for field in fieldnames})

    if evaluate_test:
        print(
            f"\n{model_name} over seeds {list(seeds)} | "
            f"test acc {aggregate['test_accuracy_mean']:.3f} "
            f"+/- {aggregate['test_accuracy_std']:.3f}, "
            f"test f1 {aggregate['test_f1_macro_mean']:.3f} "
            f"+/- {aggregate['test_f1_macro_std']:.3f}"
        )
    else:
        print(
            f"\n{model_name} over seeds {list(seeds)} | "
            "test evaluation skipped"
        )
    print(f"Seed summary saved to: {aggregate_json_path}")
    print(f"Seed runs saved to: {aggregate_csv_path}")
    return aggregate
