"""Reports for the amplitude-difference and normalized-amplitude seed repeats."""

from collections.abc import Callable, Sequence
import json
from pathlib import Path

import numpy as np


def summarize_confirmation_runs(
    output_dir: Path,
    cases: Sequence[tuple[str, str, str]],
    folder: Callable[[int, str], Path],
    save: Callable[[Path, dict], None],
) -> int:
    """Combine seed10 references and seed11/12 repeats, pairing equal seeds only."""
    results = []
    for seed in [10, 11, 12]:
        for name, _, _ in cases:
            path = folder(seed, name)
            if not (path / "results.json").exists():
                continue
            history = json.loads((path / "history.json").read_text())
            results.append(dict(
                seed=seed, condition=name, reused=seed == 10,
                result=json.loads((path / "results.json").read_text()),
                pretraining=min(
                    (row for row in history if row["phase"] == "pretraining"),
                    key=lambda row: row["val_loss"],
                ),
            ))
    groups = {}
    for name, _, _ in cases:
        values = [row for row in results if row["condition"] == name]
        if values:
            groups[name] = dict(n=len(values), **{
                metric: dict(
                    mean=float(np.mean([row["result"][metric] for row in values])),
                    sample_std=float(np.std([row["result"][metric] for row in values], ddof=1))
                    if len(values) > 1 else None,
                )
                for metric in ["test_accuracy", "test_macro_f1"]
            })
    paired = []
    for seed in [10, 11, 12]:
        pair = {row["condition"]: row["result"] for row in results if row["seed"] == seed}
        if "cfc_real" in pair and "cfc_constant" in pair:
            paired.append(dict(seed=seed, **{
                metric: pair["cfc_real"][metric] - pair["cfc_constant"][metric]
                for metric in ["test_accuracy", "test_macro_f1"]
            }))
    difference = {
        metric: dict(
            n=len(paired), mean=float(np.mean([row[metric] for row in paired])),
            sample_std=float(np.std([row[metric] for row in paired], ddof=1))
            if len(paired) > 1 else None,
        )
        for metric in ["test_accuracy", "test_macro_f1"]
    } if paired else {}
    save(output_dir / "summary.json", dict(
        completed=len(results), planned=9, results=results, per_condition=groups,
        paired_real_minus_constant=paired, paired_difference_summary=difference,
        note="Incomplete until9results; sample SD across training seeds, not persons. One target only.",
    ))
    return len(results)
