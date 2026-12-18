"""Aggregate the recording-normalization E1 run and overnight screens."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean, stdev


ROOT = Path("results/gjwifi/runs/paper_6class")
OUTPUT_ROOT = ROOT / "overnight_screen"
METRICS = ("test_accuracy", "test_f1_macro", "test_f1_weighted", "test_loss")
EXPERIMENTS = {
    "recording_minmax_cnn_cross_entropy": (
        ROOT / "recording_minmax",
        "e1_subject*_cnn_abilstm/lstm_seed1_*_summary.json",
    ),
    "recording_minmax_focal1": (
        OUTPUT_ROOT / "recording_minmax_focal1",
        "subject_*/lstm_seed1_*_summary.json",
    ),
    "recording_minmax_head64": (
        OUTPUT_ROOT / "recording_minmax_head64",
        "subject_*/lstm_seed1_*_summary.json",
    ),
    "recording_minmax_head64_focal1": (
        OUTPUT_ROOT / "recording_minmax_head64_focal1",
        "subject_*/lstm_seed1_*_summary.json",
    ),
    "recording_minmax_mlp": (
        OUTPUT_ROOT / "recording_minmax_mlp",
        "subject_*/lstm_seed1_*_summary.json",
    ),
    "window_minmax_cnn": (
        OUTPUT_ROOT / "window_minmax_cnn",
        "subject_*/lstm_seed1_*_summary.json",
    ),
}


def main() -> None:
    folds: list[dict[str, object]] = []
    for experiment, (root, pattern) in EXPERIMENTS.items():
        for path in sorted(root.glob(pattern)):
            summary = json.loads(path.read_text(encoding="utf-8"))
            metadata = dict(summary.get("dataset_metadata") or {})
            folds.append(
                {
                    "experiment": experiment,
                    "subject": int(metadata["outer_test_subjects"]),
                    "summary_path": str(path),
                    **{metric: float(summary[metric]) for metric in METRICS},
                }
            )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    fold_path = OUTPUT_ROOT / "overnight_experiment_folds.csv"
    with fold_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(folds[0]))
        writer.writeheader()
        writer.writerows(folds)

    aggregated: list[dict[str, object]] = []
    for experiment in EXPERIMENTS:
        selected = [row for row in folds if row["experiment"] == experiment]
        if not selected:
            continue
        result: dict[str, object] = {
            "experiment": experiment,
            "fold_count": len(selected),
            "subjects": " ".join(str(row["subject"]) for row in selected),
        }
        for metric in METRICS:
            values = [float(row[metric]) for row in selected]
            result[f"{metric}_mean"] = mean(values)
            result[f"{metric}_std"] = stdev(values) if len(values) > 1 else 0.0
        aggregated.append(result)

    summary_path = OUTPUT_ROOT / "overnight_experiment_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregated[0]))
        writer.writeheader()
        writer.writerows(aggregated)
    (OUTPUT_ROOT / "overnight_experiment_summary.json").write_text(
        json.dumps({"folds": folds, "experiments": aggregated}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved overnight aggregation to: {summary_path}")


if __name__ == "__main__":
    main()
