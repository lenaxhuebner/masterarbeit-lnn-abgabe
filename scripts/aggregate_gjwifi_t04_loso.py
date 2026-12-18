"""Aggregate the final E1 LOSO comparison for the selected t04 models."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path("results/gjwifi/runs/final_model_comparison/e1")
EXPERIMENTS = {"mlp_lstm_t04": "lstm", "mlp_cfc_t04": "cfc"}
METRICS = ("test_accuracy", "test_f1_macro", "test_f1_weighted", "test_loss")


def main() -> None:
    fold_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    for experiment, model in EXPERIMENTS.items():
        rows: list[dict[str, object]] = []
        for subject in range(1, 11):
            matches = sorted(
                (ROOT / experiment / f"subject_{subject:02d}").glob(
                    f"{model}_seed1_*_summary.json"
                )
            )
            if not matches:
                continue
            path = matches[-1]
            payload = json.loads(path.read_text(encoding="utf-8"))
            row: dict[str, object] = {
                "experiment": experiment,
                "subject": subject,
                "summary_path": str(path),
                "trainable_parameters": payload["trainable_parameters"],
            }
            row.update({metric: payload[metric] for metric in METRICS})
            rows.append(row)
            fold_rows.append(row)
        if rows:
            summary: dict[str, object] = {
                "experiment": experiment,
                "fold_count": len(rows),
                "subjects": " ".join(str(row["subject"]) for row in rows),
                "trainable_parameters": rows[0]["trainable_parameters"],
            }
            for metric in METRICS:
                values = np.asarray([row[metric] for row in rows], dtype=float)
                summary[f"{metric}_mean"] = float(values.mean())
                summary[f"{metric}_std"] = float(
                    values.std(ddof=1) if len(values) > 1 else 0.0
                )
            summary_rows.append(summary)

    ROOT.mkdir(parents=True, exist_ok=True)
    if fold_rows:
        with (ROOT / "e1_t04_loso_folds.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fold_rows[0]))
            writer.writeheader()
            writer.writerows(fold_rows)
    if summary_rows:
        with (ROOT / "e1_t04_loso_summary.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
            writer.writeheader()
            writer.writerows(summary_rows)
        (ROOT / "e1_t04_loso_summary.json").write_text(
            json.dumps(summary_rows, indent=2), encoding="utf-8"
        )
    print(
        f"Aggregated {len(fold_rows)} folds across "
        f"{len(summary_rows)} models in {ROOT}"
    )


if __name__ == "__main__":
    main()
