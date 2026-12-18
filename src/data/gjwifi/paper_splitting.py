"""Create environment-specific LOSO folds for the six-class GJWiFi setup."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .splitting import assign_fold
from .windowing import WINDOW_FIELDS, read_rows


DEFAULT_WINDOW_MANIFEST = Path("data/manifests/gjwifi/paper_6class/windows_1s_overlap10.csv")
DEFAULT_OUTPUT_ROOT = Path("data/manifests/gjwifi/paper_6class/losocv")
SPLIT_FIELDS = WINDOW_FIELDS + (
    "split", "split_protocol", "outer_test_subjects", "validation_fraction",
    "validation_unit", "split_seed",
)


def create_environment_folds(
    manifest_path: str | Path = DEFAULT_WINDOW_MANIFEST,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    *,
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> list[Path]:
    rows = read_rows(manifest_path)
    outputs: list[Path] = []
    for environment in (1, 2, 3):
        environment_rows = [
            row for row in rows if int(row["environment"]) == environment
        ]
        subjects = sorted({int(row["subject"]) for row in environment_rows})
        if len(subjects) != 10:
            raise ValueError(
                f"Expected 10 subjects in environment {environment}, got {subjects}"
            )
        environment_dir = Path(output_root) / f"environment_{environment}"
        environment_dir.mkdir(parents=True, exist_ok=True)
        for subject in subjects:
            assigned = assign_fold(
                environment_rows,
                subject,
                validation_fraction=validation_fraction,
                seed=seed,
            )
            for row in assigned:
                row["split_protocol"] = (
                    "environment_specific_six_class_losocv_"
                    "recording_validation_80_20"
                )
            output = environment_dir / f"fold_test_subject_{subject:02d}.csv"
            temporary = output.with_suffix(".csv.tmp")
            with temporary.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=SPLIT_FIELDS)
                writer.writeheader()
                writer.writerows(assigned)
            temporary.replace(output)
            outputs.append(output)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_WINDOW_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    outputs = create_environment_folds(
        args.manifest,
        args.output_root,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    print(f"Saved {len(outputs)} environment-specific GJWiFi folds")


if __name__ == "__main__":
    main()
