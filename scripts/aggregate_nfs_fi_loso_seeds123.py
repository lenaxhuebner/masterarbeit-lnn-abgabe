"""Aggregate NFS-Fi LOSO results across 19 folds and seeds 1, 2, and 3."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path


BASE = Path("results/nfs_fi/runs/loso")
METRICS = ("test_loss", "test_accuracy", "test_f1_macro")
ROOTS = {
    "lstm": (BASE / "lstm_seed1_100epochs", BASE / "lstm_seeds23_100epochs"),
    "cfc": (BASE / "cfc_seed1_100epochs", BASE / "cfc_seeds23_100epochs"),
}


def load_model(model: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for root in ROOTS[model]:
        for fold_dir in sorted(root.glob("fold_test_group_*")):
            for path in sorted(fold_dir.glob(f"{model}_seed[123]_*_summary.json")):
                summary = json.loads(path.read_text(encoding="utf-8"))
                if any(summary.get(metric) is None for metric in METRICS):
                    raise RuntimeError(f"Missing test metrics in {path}")
                rows.append(
                    {
                        "model": model,
                        "fold": fold_dir.name.removeprefix("fold_test_group_"),
                        "test_subjects": summary["dataset_metadata"]["outer_test_subjects"],
                        "seed": int(summary["seed"]),
                        "test_size": int(summary["split_sizes"]["test"]),
                        "best_epoch": int(summary["best_epoch"]),
                        **{metric: float(summary[metric]) for metric in METRICS},
                        "summary_path": str(path),
                    }
                )
    keys = {(str(row["fold"]), int(row["seed"])) for row in rows}
    if len(rows) != 57 or len(keys) != 57:
        raise RuntimeError(
            f"Expected 57 unique fold/seed runs for {model}, found {len(rows)}"
        )
    return rows


def fold_means(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    result = []
    for fold in sorted({str(row["fold"]) for row in rows}):
        selected = [row for row in rows if row["fold"] == fold]
        if {int(row["seed"]) for row in selected} != {1, 2, 3}:
            raise RuntimeError(f"Incomplete seeds for fold {fold}")
        result.append(
            {
                "model": selected[0]["model"],
                "fold": fold,
                "test_subjects": selected[0]["test_subjects"],
                "test_size": selected[0]["test_size"],
                **{
                    f"{metric}_seed_mean": statistics.mean(
                        float(row[metric]) for row in selected
                    )
                    for metric in METRICS
                },
                **{
                    f"{metric}_seed_sample_std": statistics.stdev(
                        float(row[metric]) for row in selected
                    )
                    for metric in METRICS
                },
            }
        )
    return result


def summarize(rows: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    result = {}
    weights = [int(row["test_size"]) for row in rows]
    for metric in METRICS:
        values = [float(row[f"{metric}_seed_mean"]) for row in rows]
        result[metric] = {
            "fold_mean_of_seed_means": statistics.mean(values),
            "fold_sample_std_of_seed_means": statistics.stdev(values),
            "sample_weighted_fold_mean": sum(v * w for v, w in zip(values, weights))
            / sum(weights),
            "mean_within_fold_seed_std": statistics.mean(
                float(row[f"{metric}_seed_sample_std"]) for row in rows
            ),
        }
    return result


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    raw = {model: load_model(model) for model in ROOTS}
    means = {model: fold_means(rows) for model, rows in raw.items()}
    lstm_by_fold = {str(row["fold"]): row for row in means["lstm"]}
    paired = []
    for cfc in means["cfc"]:
        lstm = lstm_by_fold[str(cfc["fold"])]
        paired.append(
            {
                "fold": cfc["fold"],
                "test_subjects": cfc["test_subjects"],
                "cfc_minus_lstm_test_accuracy": float(
                    cfc["test_accuracy_seed_mean"]
                )
                - float(lstm["test_accuracy_seed_mean"]),
                "cfc_minus_lstm_test_f1_macro": float(
                    cfc["test_f1_macro_seed_mean"]
                )
                - float(lstm["test_f1_macro_seed_mean"]),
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
    output = BASE / "seeds123_100epochs_comparison"
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "protocol": "19_collection_group_outer_folds",
        "seeds": [1, 2, 3],
        "selection_metric": "validation_loss",
        "models": {model: summarize(rows) for model, rows in means.items()},
        "paired_comparison": comparison,
    }
    (output / "loso_comparison_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(output / "loso_seed_runs.csv", raw["lstm"] + raw["cfc"])
    write_csv(output / "loso_fold_seed_means.csv", means["lstm"] + means["cfc"])
    write_csv(output / "loso_paired_differences.csv", paired)
    print(f"Saved three-seed NFS-Fi LOSO comparison to: {output}")


if __name__ == "__main__":
    main()
