"""Aggregate completed NFS-Fi cross-subject runs."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


METRICS = ("test_loss", "test_accuracy", "test_f1_macro")


def load_runs(
    model: str, results_root: Path, expected_folds: int
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for fold_dir in sorted(results_root.glob("fold_*")):
        summaries = sorted(fold_dir.glob(f"{model}_seed1_*_summary.json"))
        if len(summaries) != 1:
            raise RuntimeError(
                f"Expected one {model} seed-1 summary in {fold_dir}, found {len(summaries)}"
            )
        summary = json.loads(summaries[0].read_text(encoding="utf-8"))
        if any(summary.get(metric) is None for metric in METRICS):
            raise RuntimeError(f"Missing test metrics in {summaries[0]}")
        rows.append(
            {
                "model": model,
                "fold": fold_dir.name.removeprefix("fold_"),
                "test_subjects": summary["dataset_metadata"]["outer_test_subjects"],
                "test_size": int(summary["split_sizes"]["test"]),
                "best_epoch": int(summary["best_epoch"]),
                "test_loss": float(summary["test_loss"]),
                "test_accuracy": float(summary["test_accuracy"]),
                "test_f1_macro": float(summary["test_f1_macro"]),
                "summary_path": str(summaries[0]),
            }
        )
    if len(rows) != expected_folds:
        raise RuntimeError(
            f"Expected {expected_folds} {model} folds, found {len(rows)}"
        )
    return rows


def metric_summary(rows: list[dict[str, object]], metric: str) -> dict[str, float]:
    values = [float(row[metric]) for row in rows]
    weights = [int(row["test_size"]) for row in rows]
    return {
        "fold_mean": statistics.mean(values),
        "fold_sample_std": statistics.stdev(values),
        "sample_weighted_fold_mean": sum(v * w for v, w in zip(values, weights))
        / sum(weights),
        "minimum": min(values),
        "maximum": max(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("results/nfs_fi/runs/loso"),
    )
    parser.add_argument("--expected-folds", type=int, default=19)
    args = parser.parse_args()
    roots = {
        "lstm": args.base_dir / "lstm_seed1_100epochs",
        "cfc": args.base_dir / "cfc_seed1_100epochs",
    }
    runs = {
        model: load_runs(model, root, args.expected_folds)
        for model, root in roots.items()
    }
    paired = []
    lstm_by_fold = {str(row["fold"]): row for row in runs["lstm"]}
    for cfc_row in runs["cfc"]:
        fold = str(cfc_row["fold"])
        lstm_row = lstm_by_fold[fold]
        paired.append(
            {
                "fold": fold,
                "test_subjects": cfc_row["test_subjects"],
                "cfc_minus_lstm_test_accuracy": float(cfc_row["test_accuracy"])
                - float(lstm_row["test_accuracy"]),
                "cfc_minus_lstm_test_f1_macro": float(cfc_row["test_f1_macro"])
                - float(lstm_row["test_f1_macro"]),
            }
        )
    comparison = {}
    for metric in ("test_accuracy", "test_f1_macro"):
        key = f"cfc_minus_lstm_{metric}"
        values = [float(row[key]) for row in paired]
        comparison[key] = {
            "fold_mean": statistics.mean(values),
            "fold_sample_std": statistics.stdev(values),
            "cfc_better_fold_count": sum(value > 0 for value in values),
            "tie_fold_count": sum(value == 0 for value in values),
            "lstm_better_fold_count": sum(value < 0 for value in values),
        }
    output_dir = args.base_dir / "seed1_100epochs_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "protocol": f"{args.expected_folds}_cross_subject_outer_folds",
        "seed": 1,
        "selection_metric": "validation_loss",
        "models": {
            model: {metric: metric_summary(rows, metric) for metric in METRICS}
            for model, rows in runs.items()
        },
        "paired_comparison": comparison,
        "folds": runs,
    }
    (output_dir / "loso_comparison_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    with (output_dir / "loso_fold_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fieldnames = list(runs["lstm"][0])
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(runs["lstm"] + runs["cfc"])
    with (output_dir / "loso_paired_differences.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    print(f"Saved NFS-Fi LOSO comparison to: {output_dir}")


if __name__ == "__main__":
    main()
