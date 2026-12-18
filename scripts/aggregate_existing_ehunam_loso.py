"""Aggregate completed per-seed EHUNAM runs into one LOSO summary."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev

from src.experiments.ehunam.run import aggregate_loso_results


RUN_FIELDS = (
    "test_f1_macro",
    "test_accuracy",
    "test_loss",
    "train_accuracy_at_best_epoch",
    "max_train_accuracy",
    "final_train_accuracy",
    "best_checkpoint_train_accuracy",
    "best_val_f1_macro",
    "best_val_accuracy",
    "best_val_loss",
)


def _latest_runs(fold_dir: Path, model_name: str) -> list[dict[str, object]]:
    by_seed: dict[int, tuple[float, dict[str, object]]] = {}
    pattern = f"{model_name}_seed*_summary.json"
    for path in fold_dir.glob(pattern):
        summary = json.loads(path.read_text(encoding="utf-8"))
        # The glob also matches aggregate files named ``*_seeds_*``.
        # Only per-run summaries contain one scalar seed.
        if "seed" not in summary:
            continue
        seed = int(summary["seed"])
        modified = path.stat().st_mtime
        if seed not in by_seed or modified > by_seed[seed][0]:
            by_seed[seed] = (modified, summary)
    missing = {1, 2, 3}.difference(by_seed)
    if missing:
        raise RuntimeError(
            f"{fold_dir}: missing completed seeds {sorted(missing)}"
        )
    return [by_seed[seed][1] for seed in (1, 2, 3)]


def _seed_summary(runs: list[dict[str, object]]) -> dict[str, object]:
    first = runs[0]
    result: dict[str, object] = {
        "group_id": "combined_existing_seeds_1_2_3",
        "model_name": first["model_name"],
        "seeds": [1, 2, 3],
        "runs": runs,
        "checkpoint_selection_metric": "validation_loss",
        "selection_metric": first.get("selection_metric", "val_loss"),
    }
    for key in (
        "epochs",
        "learning_rate",
        "weight_decay",
        "lr_scheduler",
        "hidden_size",
        "num_layers",
        "activation",
        "cfc_backbone_units",
        "cfc_backbone_layers",
        "trainable_parameters",
        "input_size",
        "num_classes",
        "batch_size",
        "length_bucketing",
        "length_bucket_size_multiplier",
        "dataset_metadata",
        "model_metadata",
        "early_stopping_patience",
    ):
        result[key] = first.get(key)

    for key in RUN_FIELDS:
        values = [float(run[key]) for run in runs]
        result[f"{key}_mean"] = mean(values)
        result[f"{key}_std"] = stdev(values)

    best_epochs = [float(run["best_epoch"]) for run in runs]
    result["best_epoch_median"] = median(best_epochs)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--model", default="cfc")
    args = parser.parse_args()

    fold_results: dict[str, dict[str, object]] = {}
    for subject in "abcdefg":
        runs = _latest_runs(
            args.results_dir / f"fold_test_{subject}", args.model
        )
        fold_results[subject] = _seed_summary(runs)

    aggregate = aggregate_loso_results(fold_results)
    aggregate["settings_path"] = (
        "configs/ehunam/final_mlp_cfc_fixed_lr_loso_seeds123_settings.json"
    )
    summary_path = args.results_dir / "loso_summary.json"
    summary_path.write_text(json.dumps(aggregate, indent=2), encoding="utf-8")

    rows: list[dict[str, object]] = []
    for model_name, model_summary in aggregate["models"].items():
        for fold in model_summary["folds"]:
            rows.append(
                {
                    "model_name": model_name,
                    "test_subject": fold["test_subject"],
                    "test_f1_macro": fold["test_f1_macro"],
                    "test_accuracy": fold["test_accuracy"],
                    "test_loss": fold["test_loss"],
                    "best_checkpoint_train_accuracy": fold[
                        "best_checkpoint_train_accuracy"
                    ],
                    "validation_f1_macro": fold["validation_f1_macro"],
                    "validation_accuracy": fold["validation_accuracy"],
                    "validation_loss": fold["validation_loss"],
                    "best_epoch_median": fold["best_epoch_median"],
                }
            )
    csv_path = args.results_dir / "loso_folds.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Combined LOSO summary saved to: {summary_path}")
    print(f"Combined LOSO fold metrics saved to: {csv_path}")


if __name__ == "__main__":
    main()
