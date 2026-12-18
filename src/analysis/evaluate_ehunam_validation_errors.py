"""Analyse class-wise EHUNAM errors on the inner validation split.

The outer LOSO test split is deliberately never loaded by this script.  It
reconstructs each stored model from its run summary, loads the requested
validation checkpoint, and writes confusion matrices plus per-class metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path
from typing import Any

# In eingeschraenkten oder nicht interaktiven Umgebungen ist ~/.config nicht
# zwingend beschreibbar. Der Plot-Cache ist rein temporaer und darf nach /tmp.
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "lnn_har_matplotlib"),
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.data.ehunam.dataset import ACTIVITIES
from src.experiments.ehunam.run import (
    build_ehunam_model,
    load_ehunam_experiment_dataset,
)


def confusion_matrix(
    labels: np.ndarray,
    predictions: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Return a row=true, column=predicted integer confusion matrix."""
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    if labels.shape != predictions.shape:
        raise ValueError("labels and predictions must have the same shape")
    if labels.ndim != 1:
        raise ValueError("labels and predictions must be one-dimensional")
    if labels.size == 0:
        raise ValueError("labels and predictions must not be empty")
    if np.any(labels < 0) or np.any(labels >= num_classes):
        raise ValueError("labels contain an invalid class index")
    if np.any(predictions < 0) or np.any(predictions >= num_classes):
        raise ValueError("predictions contain an invalid class index")
    encoded = labels * num_classes + predictions
    return np.bincount(
        encoded,
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes)


def metrics_from_confusion(
    matrix: np.ndarray,
    class_names: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    """Calculate per-class and aggregate metrics without sklearn."""
    matrix = np.asarray(matrix, dtype=np.int64)
    num_classes = len(class_names)
    if matrix.shape != (num_classes, num_classes):
        raise ValueError("matrix shape does not match class_names")

    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    true_positive = np.diag(matrix)
    precision = np.divide(
        true_positive,
        predicted,
        out=np.zeros(num_classes, dtype=float),
        where=predicted != 0,
    )
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros(num_classes, dtype=float),
        where=support != 0,
    )
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros(num_classes, dtype=float),
        where=(precision + recall) != 0,
    )
    total = int(matrix.sum())
    per_class = [
        {
            "class_index": index,
            "activity": str(class_names[index]),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
            "predicted_count": int(predicted[index]),
        }
        for index in range(num_classes)
    ]
    return {
        "accuracy": float(true_positive.sum() / total),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=support)),
        "samples": total,
        "per_class": per_class,
    }


def _normalized_confusion(matrix: np.ndarray) -> np.ndarray:
    support = matrix.sum(axis=1, keepdims=True)
    return np.divide(
        matrix,
        support,
        out=np.zeros_like(matrix, dtype=float),
        where=support != 0,
    )


def _optional_int(value: object, default: int) -> int:
    return default if value is None else int(value)


def _optional_float(value: object, default: float) -> float:
    return default if value is None else float(value)


def build_model_from_summary(
    summary: dict[str, Any],
    device: torch.device,
) -> nn.Module:
    """Reconstruct the exact encoded temporal model stored in a run summary."""
    metadata = dict(summary.get("model_metadata") or {})
    cnn_channels = metadata.get("encoder_cnn_channels")
    if cnn_channels is None:
        cnn_channels = (8, 16)

    model = build_ehunam_model(
        model_name=str(summary["model_name"]),
        input_size=int(summary["input_size"]),
        num_classes=int(summary["num_classes"]),
        hidden_size=int(summary["hidden_size"]),
        num_layers=int(summary["num_layers"]),
        activation=str(summary.get("activation", "lstm_internal")),
        wiring_sparsity_level=_optional_float(
            summary.get("wiring_sparsity_level"), 0.2
        ),
        ode_unfolds=_optional_int(summary.get("ode_unfolds"), 6),
        cnn_channels=_optional_int(summary.get("cnn_channels"), 32),
        cnn_kernel_size=_optional_int(summary.get("cnn_kernel_size"), 3),
        cfc_backbone_units=_optional_int(
            summary.get("cfc_backbone_units"), 128
        ),
        cfc_backbone_layers=_optional_int(
            summary.get("cfc_backbone_layers"), 1
        ),
        temporal_dropout=_optional_float(
            summary.get("temporal_dropout"), 0.0
        ),
        lstm_aggregation=str(summary.get("lstm_aggregation") or "last"),
        lstm_classifier_hidden_size=summary.get(
            "lstm_classifier_hidden_size"
        ),
        lstm_classifier_dropout=_optional_float(
            summary.get("lstm_classifier_dropout"), 0.0
        ),
        lstm_bidirectional=bool(summary.get("lstm_bidirectional", False)),
        encoder_name=str(metadata.get("encoder_name") or "mlp"),
        encoder_output_size=_optional_int(
            metadata.get("encoder_output_size"), 32
        ),
        encoder_hidden_size=_optional_int(
            metadata.get("encoder_hidden_size"), 64
        ),
        encoder_dropout=_optional_float(metadata.get("encoder_dropout"), 0.0),
        encoder_activation=str(metadata.get("encoder_activation") or "relu"),
        encoder_num_layers=_optional_int(
            metadata.get("encoder_num_layers"), 2
        ),
        encoder_amplitude_output_size=metadata.get(
            "encoder_amplitude_output_size"
        ),
        encoder_phase_output_size=metadata.get("encoder_phase_output_size"),
        encoder_fusion_mode=str(
            metadata.get("encoder_fusion") or "concatenate"
        ),
        encoder_cnn_channels=tuple(int(value) for value in cnn_channels),
        encoder_cnn_kernel_size=_optional_int(
            metadata.get("encoder_cnn_kernel_size"), 5
        ),
        encoder_cnn_pooled_subcarriers=_optional_int(
            metadata.get("encoder_cnn_pooled_subcarriers"), 8
        ),
        temporal_conv_enabled=bool(
            metadata.get("temporal_conv_enabled", False)
        ),
        temporal_conv_kernel_size=_optional_int(
            metadata.get("temporal_conv_kernel_size"), 3
        ),
        temporal_conv_dropout=_optional_float(
            metadata.get("temporal_conv_dropout"), 0.0
        ),
    )
    return model.to(device)


@torch.no_grad()
def validation_predictions(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return labels, predictions and sample-mean cross-entropy."""
    model.eval()
    labels: list[torch.Tensor] = []
    predictions: list[torch.Tensor] = []
    total_loss = 0.0
    total_samples = 0
    for batch in dataloader:
        batch_labels = batch["label"].to(device)
        logits = model(
            batch["signals"].to(device),
            batch["delta_times"].to(device),
            batch["length"].to(device),
        )
        total_loss += float(
            nn.functional.cross_entropy(
                logits,
                batch_labels,
                reduction="sum",
            ).item()
        )
        total_samples += int(batch_labels.numel())
        labels.append(batch_labels.cpu())
        predictions.append(logits.argmax(dim=1).cpu())
    return (
        torch.cat(labels).numpy(),
        torch.cat(predictions).numpy(),
        total_loss / total_samples,
    )


def _write_matrix(
    path: Path,
    matrix: np.ndarray,
    class_names: list[str],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true/predicted", *class_names])
        for activity, row in zip(class_names, matrix, strict=True):
            writer.writerow([activity, *row.tolist()])


def _write_per_class(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot_confusion(
    path: Path,
    normalized: np.ndarray,
    class_names: list[str],
    title: str,
) -> None:
    figure, axis = plt.subplots(figsize=(6.4, 5.4))
    image = axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    figure.colorbar(image, ax=axis, label="Anteil innerhalb der wahren Klasse")
    axis.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Vorhergesagte Aktivität",
        ylabel="Wahre Aktivität",
        title=title,
    )
    for row in range(normalized.shape[0]):
        for column in range(normalized.shape[1]):
            value = normalized[row, column]
            axis.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 0.5 else "black",
                fontsize=8,
            )
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _write_analysis(
    output_dir: Path,
    matrix: np.ndarray,
    class_names: list[str],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    normalized = _normalized_confusion(matrix)
    metrics = metrics_from_confusion(matrix, class_names)
    result = {**metadata, **metrics}
    (output_dir / "validation_error_analysis.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    _write_matrix(
        output_dir / "validation_confusion_counts.csv",
        matrix,
        class_names,
    )
    _write_matrix(
        output_dir / "validation_confusion_normalized.csv",
        normalized,
        class_names,
    )
    _write_per_class(
        output_dir / "validation_per_class_metrics.csv",
        metrics["per_class"],
    )
    _plot_confusion(
        output_dir / "validation_confusion_matrix.pdf",
        normalized,
        class_names,
        str(metadata["title"]),
    )
    return result


def _discover_summaries(results_root: Path) -> list[Path]:
    summaries = []
    for path in sorted(results_root.rglob("*_summary.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(value, dict) and value.get("run_id") and (
            value.get("best_f1_checkpoint_path") or value.get("checkpoint_path")
        ):
            summaries.append(path)
    return summaries


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(name)


def analyse_summary(
    summary_path: Path,
    output_dir: Path,
    device: torch.device,
    checkpoint_kind: str,
    batch_size: int | None,
) -> tuple[dict[str, Any], np.ndarray, list[str]]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    checkpoint_key = (
        "best_f1_checkpoint_path"
        if checkpoint_kind == "best_f1"
        else "checkpoint_path"
    )
    checkpoint = Path(summary[checkpoint_key])
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")

    dataset_metadata = dict(summary.get("dataset_metadata") or {})
    feature_representation = str(
        dataset_metadata.get("feature_representation") or "amplitude"
    )
    bundle = load_ehunam_experiment_dataset(
        summary["dataset_path"],
        seed=int(summary["seed"]),
        feature_representation=feature_representation,
        normalization_path=dataset_metadata.get("normalization_path"),
    )
    # Absichtlich nur die innere Validierungsmenge. test_indices werden in
    # diesem Analysepfad weder als Subset noch als DataLoader materialisiert.
    loader = DataLoader(
        Subset(
            bundle.dataset,
            [int(index) for index in bundle.validation_indices],
        ),
        batch_size=batch_size or int(summary["batch_size"]),
        shuffle=False,
        collate_fn=bundle.collate_fn,
    )
    model = build_model_from_summary(summary, device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    labels, predictions, loss = validation_predictions(model, loader, device)
    class_names = [
        str(value)
        for value in dataset_metadata.get("activities", list(ACTIVITIES))
    ]
    matrix = confusion_matrix(labels, predictions, len(class_names))
    metadata = {
        "title": (
            f"{summary['run_id']} – innere Validierung "
            f"({checkpoint_kind})"
        ),
        "run_id": str(summary["run_id"]),
        "summary_path": str(summary_path),
        "checkpoint_path": str(checkpoint),
        "checkpoint_kind": checkpoint_kind,
        "split": "validation",
        "outer_test_evaluated": False,
        "dataset_path": str(summary["dataset_path"]),
        "outer_test_subject": dataset_metadata.get("outer_test_subject"),
        "seed": int(summary["seed"]),
        "model_name": str(summary["model_name"]),
        "validation_loss": float(loss),
        "class_names": class_names,
    }
    result = _write_analysis(output_dir, matrix, class_names, metadata)
    return result, matrix, class_names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--summary",
        type=Path,
        action="append",
        help="Single-run summary; may be specified more than once.",
    )
    source.add_argument(
        "--results-root",
        type=Path,
        help="Recursively analyse all completed single-run summaries.",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--checkpoint",
        choices=("best_f1", "best_loss"),
        default="best_f1",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()

    if args.results_root is not None:
        summaries = _discover_summaries(args.results_root)
        default_output = args.results_root / "validation_error_analysis"
    else:
        summaries = list(args.summary)
        default_output = summaries[0].parent / "validation_error_analysis"
    if not summaries:
        raise FileNotFoundError("No completed single-run summaries found")
    output_root = args.output_dir or default_output
    device = _device(args.device)

    index_rows: list[dict[str, Any]] = []
    grouped: dict[str, dict[str, Any]] = {}
    for summary_path in summaries:
        if args.results_root is not None:
            relative_parent = summary_path.parent.relative_to(args.results_root)
            group = relative_parent.parts[0] if relative_parent.parts else "runs"
            run_output = output_root / "runs" / relative_parent / summary_path.stem
        else:
            group = summary_path.parent.name
            run_output = output_root / summary_path.stem
        result, matrix, class_names = analyse_summary(
            summary_path,
            run_output,
            device,
            args.checkpoint,
            args.batch_size,
        )
        index_rows.append(
            {
                "group": group,
                "run_id": result["run_id"],
                "outer_test_subject": result["outer_test_subject"],
                "seed": result["seed"],
                "validation_loss": result["validation_loss"],
                "validation_accuracy": result["accuracy"],
                "validation_macro_f1": result["macro_f1"],
                "output_dir": str(run_output),
            }
        )
        aggregate = grouped.setdefault(
            group,
            {
                "matrix": np.zeros_like(matrix),
                "class_names": class_names,
                "weighted_loss_sum": 0.0,
                "samples": 0,
                "runs": [],
            },
        )
        if aggregate["class_names"] != class_names:
            raise ValueError(f"Inconsistent class order in group {group}")
        aggregate["matrix"] += matrix
        aggregate["weighted_loss_sum"] += (
            float(result["validation_loss"]) * int(result["samples"])
        )
        aggregate["samples"] += int(result["samples"])
        aggregate["runs"].append(str(result["run_id"]))
        print(
            f"{result['run_id']}: validation macro-F1 "
            f"{result['macro_f1']:.4f}, accuracy {result['accuracy']:.4f}",
            flush=True,
        )

    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / "validation_runs.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(index_rows[0]))
        writer.writeheader()
        writer.writerows(index_rows)

    for group, aggregate in grouped.items():
        samples = int(aggregate["samples"])
        _write_analysis(
            output_root / "aggregates" / group,
            aggregate["matrix"],
            aggregate["class_names"],
            {
                "title": f"{group} – aggregierte innere Validierung",
                "group": group,
                "runs": aggregate["runs"],
                "checkpoint_kind": args.checkpoint,
                "split": "validation",
                "outer_test_evaluated": False,
                "validation_loss": (
                    float(aggregate["weighted_loss_sum"]) / samples
                ),
                "class_names": aggregate["class_names"],
            },
        )
    print(f"Saved validation error analysis to: {output_root}")


if __name__ == "__main__":
    main()
