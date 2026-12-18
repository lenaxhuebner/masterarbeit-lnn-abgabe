"""Shared aggregation and report output for validation-only searches."""

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def validation_score(summary: Mapping[str, Any]) -> float:
    return float(summary["best_val_f1_macro_mean"])


def summarize_validation_trial(
    trial: Mapping[str, Any],
    split_seeds: Sequence[int],
    summaries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Average the validation metrics equally across the supplied splits."""
    return {
        "trial": trial["name"],
        "split_seeds": ",".join(str(value) for value in split_seeds),
        "mean_val_f1_macro": sum(validation_score(summary) for summary in summaries)
        / len(summaries),
        "mean_val_loss": sum(float(summary["best_val_loss_mean"]) for summary in summaries)
        / len(summaries),
        **{key: value for key, value in trial.items() if key != "name"},
    }


def write_validation_leaderboard(
    rows: Sequence[dict[str, Any]],
    output_dir: Path,
    name: str,
    *,
    parameter_fields: Sequence[str],
) -> None:
    """Rank by mean validation Macro-F1 and retain the model-specific columns."""
    ranked = sorted(rows, key=lambda row: float(row["mean_val_f1_macro"]), reverse=True)
    (output_dir / f"{name}.json").write_text(
        json.dumps({"runs": ranked}, indent=2) + "\n", encoding="utf-8"
    )
    fields = [
        "rank", "trial", "split_seeds", "mean_val_f1_macro", "mean_val_loss",
        *parameter_fields,
    ]
    with (output_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for rank, row in enumerate(ranked, start=1):
            writer.writerow({"rank": rank, **{field: row[field] for field in fields[1:]}})
