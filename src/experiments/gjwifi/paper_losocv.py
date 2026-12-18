"""Run and aggregate environment-specific six-class GJWiFi LOSOCV folds."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.experiments.config_runner import run_config
from src.experiments.gjwifi.run import run_multiple_seeds


DEFAULT_MANIFEST_ROOT = Path("data/manifests/gjwifi/paper_6class/losocv")
DEFAULT_RESULTS_ROOT = Path("results/gjwifi/runs/paper_6class/losocv")
PAPER_METRICS = (
    "test_accuracy_mean",
    "test_precision_weighted_mean",
    "test_recall_weighted_mean",
    "test_f1_weighted_mean",
    "test_f1_macro_mean",
)


def _fold_manifests(
    manifest_root: Path, environments: tuple[int, ...]
) -> list[Path]:
    manifests: list[Path] = []
    for environment in environments:
        manifests.extend(
            sorted((manifest_root / f"environment_{environment}").glob("*.csv"))
        )
    if not manifests:
        raise ValueError("No GJWiFi LOSOCV manifests selected")
    return manifests


def run_losocv(
    settings_path: str | Path,
    *,
    manifest_root: str | Path = DEFAULT_MANIFEST_ROOT,
    results_root: str | Path = DEFAULT_RESULTS_ROOT,
    environments: tuple[int, ...] = (1, 2, 3),
) -> dict[str, object]:
    settings_path = Path(settings_path)
    manifests = _fold_manifests(Path(manifest_root), environments)
    results_root = Path(results_root)
    rows: list[dict[str, object]] = []
    for position, manifest in enumerate(manifests, 1):
        environment = int(manifest.parent.name.rsplit("_", 1)[1])
        subject = int(manifest.stem.rsplit("_", 1)[1])
        fold_dir = results_root / f"environment_{environment}" / f"subject_{subject:02d}"
        print(
            f"GJWiFi paper LOSOCV: fold {position}/{len(manifests)} "
            f"(E{environment}, subject {subject})",
            flush=True,
        )
        result = run_config(
            settings_path=settings_path,
            run_multiple_seeds=run_multiple_seeds,
            dataset_path=manifest,
            results_dir=fold_dir,
        )
        if not isinstance(result, dict) or "test_accuracy_mean" not in result:
            raise ValueError("Paper LOSOCV requires one model per settings file")
        row: dict[str, object] = {
            "environment": environment,
            "test_subject": subject,
            "manifest": str(manifest),
            "results_dir": str(fold_dir),
        }
        row.update({metric: result.get(metric) for metric in PAPER_METRICS})
        rows.append(row)

    aggregate: dict[str, object] = {
        "settings_path": str(settings_path),
        "fold_count": len(rows),
        "environments": list(environments),
        "folds": rows,
    }
    for environment in environments:
        selected = [row for row in rows if row["environment"] == environment]
        aggregate[f"environment_{environment}"] = {
            "fold_count": len(selected),
            **{
                metric: float(np.mean([float(row[metric]) for row in selected]))
                for metric in PAPER_METRICS
            },
        }
    aggregate["overall"] = {
        metric: float(np.mean([float(row[metric]) for row in rows]))
        for metric in PAPER_METRICS
    }
    results_root.mkdir(parents=True, exist_ok=True)
    csv_path = results_root / "losocv_folds.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (results_root / "losocv_summary.json").write_text(
        json.dumps(aggregate, indent=2), encoding="utf-8"
    )
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings", type=Path)
    parser.add_argument("--manifest-root", type=Path, default=DEFAULT_MANIFEST_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--environments", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()
    environments = tuple(args.environments)
    if len(set(environments)) != len(environments) or any(
        value not in (1, 2, 3) for value in environments
    ):
        parser.error("--environments must contain unique values from 1, 2, 3")
    run_losocv(
        args.settings,
        manifest_root=args.manifest_root,
        results_root=args.results_root,
        environments=environments,
    )


if __name__ == "__main__":
    main()
