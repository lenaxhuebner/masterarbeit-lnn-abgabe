"""Create LOSO test confusion matrices from completed EHUNAM runs.

Each stored best-loss checkpoint is evaluated only on its outer held-out test
subject.  Matrices are pooled across seeds for each subject and across all
subjects and seeds for the complete model.  Rows denote true activities and
columns predicted activities.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.analysis.evaluate_ehunam_validation_errors import (
    _device,
    _normalized_confusion,
    _plot_confusion,
    _write_matrix,
    _write_per_class,
    build_model_from_summary,
    confusion_matrix,
    metrics_from_confusion,
    validation_predictions,
)
from src.data.ehunam.dataset import ACTIVITIES
from src.experiments.ehunam.run import load_ehunam_experiment_dataset


def discover_run_summaries(results_root: Path) -> list[Path]:
    """Return completed single-seed summaries below ``results_root``."""
    summaries: list[Path] = []
    for path in sorted(results_root.rglob("*_summary.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(value, dict):
            continue
        if not isinstance(value.get("seed"), int):
            continue
        if value.get("run_id") and value.get("checkpoint_path"):
            summaries.append(path)
    return summaries


def evaluate_test_summary(
    summary_path: Path,
    device: torch.device,
    batch_size: int | None,
) -> tuple[dict[str, Any], np.ndarray, list[str]]:
    """Evaluate one best-loss checkpoint on its outer LOSO test split."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    checkpoint = Path(summary["checkpoint_path"])
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")

    dataset_metadata = dict(summary.get("dataset_metadata") or {})
    bundle = load_ehunam_experiment_dataset(
        summary["dataset_path"],
        seed=int(summary["seed"]),
        feature_representation=str(
            dataset_metadata.get("feature_representation") or "amplitude"
        ),
        normalization_path=dataset_metadata.get("normalization_path"),
    )
    loader = DataLoader(
        Subset(
            bundle.dataset,
            [int(index) for index in bundle.test_indices],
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
    metrics = metrics_from_confusion(matrix, class_names)
    result = {
        "run_id": str(summary["run_id"]),
        "summary_path": str(summary_path),
        "checkpoint_path": str(checkpoint),
        "checkpoint_selection": "minimum_validation_loss",
        "split": "outer_loso_test",
        "test_subject": str(dataset_metadata["outer_test_subject"]),
        "seed": int(summary["seed"]),
        "model_name": str(summary["model_name"]),
        "loss": float(loss),
        **metrics,
    }
    return result, matrix, class_names


def write_aggregate(
    output_dir: Path,
    matrix: np.ndarray,
    class_names: list[str],
    *,
    title: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Write counts, row-normalized values, metrics, JSON and a PDF plot."""
    output_dir.mkdir(parents=True, exist_ok=True)
    normalized = _normalized_confusion(matrix)
    metrics = metrics_from_confusion(matrix, class_names)
    result = {**metadata, **metrics, "class_names": class_names}
    (output_dir / "test_confusion_analysis.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    _write_matrix(output_dir / "test_confusion_counts.csv", matrix, class_names)
    _write_matrix(
        output_dir / "test_confusion_normalized.csv",
        normalized,
        class_names,
    )
    _write_per_class(
        output_dir / "test_per_class_metrics.csv",
        metrics["per_class"],
    )
    _plot_confusion(
        output_dir / "test_confusion_matrix.pdf",
        normalized,
        class_names,
        title,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()

    summaries = discover_run_summaries(args.results_root)
    if not summaries:
        raise FileNotFoundError("No completed single-seed summaries found")
    output_root = args.output_dir or args.results_root / "test_confusions"
    device = _device(args.device)

    run_rows: list[dict[str, Any]] = []
    class_names: list[str] | None = None
    total_matrix: np.ndarray | None = None
    subject_matrices: dict[str, np.ndarray] = {}
    subject_runs: dict[str, list[str]] = {}
    model_names: set[str] = set()

    for index, summary_path in enumerate(summaries, start=1):
        result, matrix, current_names = evaluate_test_summary(
            summary_path,
            device,
            args.batch_size,
        )
        if class_names is None:
            class_names = current_names
            total_matrix = np.zeros_like(matrix)
        elif class_names != current_names:
            raise ValueError("Inconsistent class order across runs")
        assert total_matrix is not None
        total_matrix += matrix
        subject = str(result["test_subject"])
        subject_matrices.setdefault(subject, np.zeros_like(matrix))
        subject_matrices[subject] += matrix
        subject_runs.setdefault(subject, []).append(str(result["run_id"]))
        model_names.add(str(result["model_name"]))
        run_rows.append(result)
        print(
            f"[{index:02d}/{len(summaries):02d}] {result['run_id']}: "
            f"test macro-F1 {result['macro_f1']:.4f}, "
            f"accuracy {result['accuracy']:.4f}",
            flush=True,
        )

    if len(model_names) != 1:
        raise ValueError(f"Expected one model per results root, got {model_names}")
    assert class_names is not None and total_matrix is not None
    model_name = next(iter(model_names))
    output_root.mkdir(parents=True, exist_ok=True)
    run_fields = [
        "run_id",
        "test_subject",
        "seed",
        "model_name",
        "loss",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "samples",
        "summary_path",
        "checkpoint_path",
        "checkpoint_selection",
        "split",
    ]
    with (output_root / "test_confusion_runs.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=run_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(run_rows)

    for subject in sorted(subject_matrices):
        write_aggregate(
            output_root / "subjects" / f"test_{subject}",
            subject_matrices[subject],
            class_names,
            title=f"{model_name.upper()} – Testperson {subject.upper()}",
            metadata={
                "model_name": model_name,
                "split": "outer_loso_test",
                "test_subject": subject,
                "runs": subject_runs[subject],
                "seeds": sorted(
                    int(row["seed"])
                    for row in run_rows
                    if row["test_subject"] == subject
                ),
            },
        )

    overall = write_aggregate(
        output_root / "overall",
        total_matrix,
        class_names,
        title=f"{model_name.upper()} – aggregierter LOSO-Test",
        metadata={
            "model_name": model_name,
            "split": "outer_loso_test",
            "aggregation": "pooled_predictions_across_subjects_and_seeds",
            "runs": [str(row["run_id"]) for row in run_rows],
            "test_subjects": sorted(subject_matrices),
            "seeds": sorted({int(row["seed"]) for row in run_rows}),
        },
    )
    print(
        f"Overall pooled test macro-F1 {overall['macro_f1']:.4f}, "
        f"accuracy {overall['accuracy']:.4f}",
        flush=True,
    )
    print(f"Saved test confusion analysis to: {output_root}", flush=True)


if __name__ == "__main__":
    main()
