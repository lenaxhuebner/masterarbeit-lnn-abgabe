"""Create EHUNAM outer-LOSO manifests with recording-wise validation splits."""

import argparse
import math
import random
from pathlib import Path

from .splitting import (
    read_manifest,
    recording_group_metadata,
    split_summary,
    validate_split_integrity,
    write_split_manifest,
)


DEFAULT_INPUT_PATH = Path(
    "data/manifests/ehunam/har_irregular_single_label_sets_05_06_windows_1s.csv"
)
DEFAULT_OUTPUT_DIR = Path("data/manifests/ehunam/loso")
DEFAULT_SUBJECTS = ("a", "b", "c", "d", "e", "f", "g")
DEFAULT_VALIDATION_FRACTION = 0.2
DEFAULT_SPLIT_SEED = 42
SPLIT_PROTOCOL = "subject_loso_recording_validation_80_20"


def assign_loso_fold(
    rows: list[dict[str, str]],
    test_subject: str,
    *,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    split_seed: int = DEFAULT_SPLIT_SEED,
) -> list[dict[str, str]]:
    """Assign one test subject and split all other recordings about 80/20.

    Validation groups are sampled separately per activity.  Thus all classes
    remain represented, while every receiver and every window from one
    physical recording stays in exactly one split.
    """
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")

    available_subjects = {row["subject"] for row in rows}
    if test_subject not in available_subjects:
        raise ValueError(f"Unknown test subject: {test_subject}")

    metadata = recording_group_metadata(rows)
    groups_by_activity: dict[str, list[str]] = {}
    test_groups = set()
    for group, (subject, activity) in metadata.items():
        if subject == test_subject:
            test_groups.add(group)
        else:
            groups_by_activity.setdefault(activity, []).append(group)

    activity_names = sorted(groups_by_activity)
    total_development_groups = sum(len(groups) for groups in groups_by_activity.values())
    target_validation_count = round(total_development_groups * validation_fraction)
    if target_validation_count < len(activity_names):
        raise ValueError(
            "validation_fraction is too small to represent every activity"
        )

    validation_counts = {
        activity: max(
            1, math.floor(len(groups_by_activity[activity]) * validation_fraction)
        )
        for activity in activity_names
    }
    # Rundung findet zunaechst je Klasse statt. Verbleibende Gruppen werden
    # nach dem Groesste-Rest-Verfahren verteilt, sodass der Gesamtsplit auch
    # bei 66 Aufnahmegruppen naeher an 20 Prozent liegt (13 statt 12 Gruppen).
    remaining = target_validation_count - sum(validation_counts.values())
    tie_order = list(activity_names)
    random.Random(f"{split_seed}:{test_subject}:quota").shuffle(tie_order)
    ranked_activities = sorted(
        tie_order,
        key=lambda activity: (
            len(groups_by_activity[activity]) * validation_fraction
            - validation_counts[activity]
        ),
        reverse=True,
    )
    while remaining > 0:
        eligible = [
            activity
            for activity in ranked_activities
            if validation_counts[activity] < len(groups_by_activity[activity]) - 1
        ]
        if not eligible:
            raise ValueError("Not enough recordings for the validation split")
        for activity in eligible:
            if remaining == 0:
                break
            validation_counts[activity] += 1
            remaining -= 1

    validation_groups = set()
    for activity, groups in sorted(groups_by_activity.items()):
        ordered_groups = sorted(groups)
        # A string seed is stable across Python processes and gives every
        # outer fold and activity an independent, reproducible shuffle.
        random.Random(f"{split_seed}:{test_subject}:{activity}").shuffle(
            ordered_groups
        )
        validation_count = validation_counts[activity]
        if validation_count >= len(ordered_groups):
            raise ValueError(
                f"Not enough {activity!r} recordings outside test subject "
                f"{test_subject!r} for train and validation"
            )
        validation_groups.update(ordered_groups[:validation_count])

    result = []
    for row in rows:
        group = row["recording_group_id"]
        if group in test_groups:
            split = "test"
        elif group in validation_groups:
            split = "validation"
        else:
            split = "train"
        result.append(
            {
                **row,
                "split": split,
                "split_protocol": SPLIT_PROTOCOL,
                "outer_test_subject": test_subject,
                "validation_fraction": str(validation_fraction),
                "split_seed": str(split_seed),
            }
        )

    validate_split_integrity(
        result, allow_train_validation_subject_overlap=True
    )
    test_subjects = {row["subject"] for row in result if row["split"] == "test"}
    if test_subjects != {test_subject}:
        raise ValueError(
            f"Expected only {test_subject!r} in test, got {sorted(test_subjects)}"
        )
    return result


def create_loso_folds(
    rows: list[dict[str, str]],
    subjects: tuple[str, ...] = DEFAULT_SUBJECTS,
    *,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    split_seed: int = DEFAULT_SPLIT_SEED,
) -> dict[str, list[dict[str, str]]]:
    """Return one outer test fold per subject."""
    if not subjects:
        raise ValueError("subjects must not be empty")
    if len(subjects) != len(set(subjects)):
        raise ValueError("subjects must not contain duplicates")
    available_subjects = {row["subject"] for row in rows}
    if available_subjects != set(subjects):
        missing = set(subjects) - available_subjects
        unexpected = available_subjects - set(subjects)
        details = []
        if missing:
            details.append("missing=" + ",".join(sorted(missing)))
        if unexpected:
            details.append("unexpected=" + ",".join(sorted(unexpected)))
        raise ValueError("Subject set does not match LOSO protocol: " + "; ".join(details))
    return {
        subject: assign_loso_fold(
            rows,
            subject,
            validation_fraction=validation_fraction,
            split_seed=split_seed,
        )
        for subject in subjects
    }


def write_loso_folds(
    input_path: str | Path = DEFAULT_INPUT_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    subjects: tuple[str, ...] = DEFAULT_SUBJECTS,
    *,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    split_seed: int = DEFAULT_SPLIT_SEED,
) -> dict[str, Path]:
    """Create and write all outer-LOSO window manifests."""
    rows, fieldnames = read_manifest(input_path)
    folds = create_loso_folds(
        rows,
        subjects,
        validation_fraction=validation_fraction,
        split_seed=split_seed,
    )
    output_dir = Path(output_dir)
    return {
        subject: write_split_manifest(
            fold_rows, fieldnames, output_dir / f"fold_test_{subject}.csv"
        )
        for subject, fold_rows in folds.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--subjects", nargs="+", default=list(DEFAULT_SUBJECTS))
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=DEFAULT_VALIDATION_FRACTION,
    )
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    args = parser.parse_args()

    paths = write_loso_folds(
        args.input,
        args.output_dir,
        tuple(args.subjects),
        validation_fraction=args.validation_fraction,
        split_seed=args.split_seed,
    )
    for test_subject, path in paths.items():
        rows, _ = read_manifest(path)
        print(f"test_subject={test_subject} path={path}")
        for line in split_summary(rows):
            print(f"  {line}")


if __name__ == "__main__":
    main()
