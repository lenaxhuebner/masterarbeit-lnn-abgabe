"""Leakage-safe person-wise LOSO splits for GJWiFi windows."""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from .windowing import DEFAULT_OUTPUT_PATH as DEFAULT_WINDOW_MANIFEST, WINDOW_FIELDS


DEFAULT_OUTPUT_DIR = Path("data/manifests/gjwifi/loso_recording_validation_80_20")
VALIDATION_FRACTION = 0.2
SPLIT_SEED = 42
SPLIT_PROTOCOL = "loso_test_subject_recording_validation_80_20"
TRAIN_VALIDATION_PROTOCOL = "all_subjects_recording_train_validation_80_20"
SPLIT_FIELDS = WINDOW_FIELDS + (
    "split", "split_protocol", "outer_test_subjects", "validation_fraction",
    "validation_unit", "split_seed",
)


def read_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty GJWiFi manifest: {path}")
    return rows


def _validation_recordings(
    rows: list[dict[str, str]], test_subject: int, fraction: float, seed: int
) -> set[str]:
    strata: dict[tuple[int, int], set[str]] = defaultdict(set)
    for row in rows:
        subject = int(row["subject"])
        if subject != test_subject:
            strata[(subject, int(row["label"]))].add(row["recording_id"])
    selected: set[str] = set()
    for (subject, label), recording_ids in sorted(strata.items()):
        ordered = sorted(recording_ids)
        random.Random(f"{seed}:{test_subject}:{subject}:{label}").shuffle(ordered)
        count = min(len(ordered) - 1, max(1, round(len(ordered) * fraction)))
        selected.update(ordered[:count])
    return selected


def assign_fold(
    rows: list[dict[str, str]], test_subject: int, *,
    validation_fraction: float = VALIDATION_FRACTION, seed: int = SPLIT_SEED,
) -> list[dict[str, object]]:
    if not 1 <= test_subject <= 30:
        raise ValueError("test_subject must be between 1 and 30")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    available = {int(row["subject"]) for row in rows}
    if test_subject not in available:
        raise ValueError(f"Test subject {test_subject} is absent from the manifest")
    validation = _validation_recordings(rows, test_subject, validation_fraction, seed)
    result: list[dict[str, object]] = []
    for row in rows:
        split = (
            "test" if int(row["subject"]) == test_subject
            else "validation" if row["recording_id"] in validation
            else "train"
        )
        assigned: dict[str, object] = dict(row)
        assigned.update(
            {
                "split": split, "split_protocol": SPLIT_PROTOCOL,
                "outer_test_subjects": str(test_subject),
                "validation_fraction": validation_fraction,
                "validation_unit": "complete_recording_within_training_subject_and_activity",
                "split_seed": seed,
            }
        )
        result.append(assigned)
    # Every physical recording must belong to exactly one split.
    recording_splits: dict[str, set[str]] = defaultdict(set)
    for row in result:
        recording_splits[str(row["recording_id"])].add(str(row["split"]))
    leaking = {key: value for key, value in recording_splits.items() if len(value) != 1}
    if leaking:
        raise ValueError(f"Recordings occur in multiple splits: {leaking}")
    for split in ("train", "validation", "test"):
        if not any(row["split"] == split for row in result):
            raise ValueError(f"Fold for subject {test_subject} has no {split} rows")
    return result


def assign_train_validation(
    rows: list[dict[str, str]], *,
    validation_fraction: float = VALIDATION_FRACTION, seed: int = SPLIT_SEED,
) -> list[dict[str, object]]:
    """Split every subject by complete recordings without creating a test set."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    validation = _validation_recordings(rows, 0, validation_fraction, seed)
    result: list[dict[str, object]] = []
    for row in rows:
        assigned: dict[str, object] = dict(row)
        assigned.update(
            {
                "split": (
                    "validation" if row["recording_id"] in validation else "train"
                ),
                "split_protocol": TRAIN_VALIDATION_PROTOCOL,
                "outer_test_subjects": "",
                "validation_fraction": validation_fraction,
                "validation_unit": (
                    "complete_recording_within_subject_and_activity"
                ),
                "split_seed": seed,
            }
        )
        result.append(assigned)
    recording_splits: dict[str, set[str]] = defaultdict(set)
    for row in result:
        recording_splits[str(row["recording_id"])].add(str(row["split"]))
    leaking = {key: value for key, value in recording_splits.items() if len(value) != 1}
    if leaking:
        raise ValueError(f"Recordings occur in multiple splits: {leaking}")
    for split in ("train", "validation"):
        if not any(row["split"] == split for row in result):
            raise ValueError(f"All-subject split has no {split} rows")
    return result


def write_fold(rows: list[dict[str, object]], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SPLIT_FIELDS)
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(output)
    return output


def create_folds(
    manifest_path: str | Path = DEFAULT_WINDOW_MANIFEST,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    test_subjects: tuple[int, ...] = tuple(range(1, 31)),
    *, validation_fraction: float = VALIDATION_FRACTION, seed: int = SPLIT_SEED,
) -> list[Path]:
    rows = read_rows(manifest_path)
    outputs = []
    for subject in test_subjects:
        fold = assign_fold(
            rows, subject, validation_fraction=validation_fraction, seed=seed
        )
        outputs.append(write_fold(fold, Path(output_dir) / f"fold_test_subject_{subject:02d}.csv"))
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_WINDOW_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--test-subjects", type=int, nargs="+", default=list(range(1, 31)))
    parser.add_argument("--validation-fraction", type=float, default=VALIDATION_FRACTION)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args()
    outputs = create_folds(
        args.manifest, args.output_dir, tuple(args.test_subjects),
        validation_fraction=args.validation_fraction, seed=args.seed,
    )
    print(f"Saved {len(outputs)} GJWiFi LOSO folds to: {args.output_dir}")


if __name__ == "__main__":
    main()
