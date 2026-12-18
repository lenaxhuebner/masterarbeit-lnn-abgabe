"""Leakage-safe NFS-Fi splits over simultaneous collection groups."""

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from .preprocessing import DEFAULT_MANIFEST_PATH, MANIFEST_FIELDS


DEFAULT_OUTPUT_DIR = Path(
    "data/manifests/nfs_fi/group_test_sample_validation_90_10"
)
VALIDATION_FRACTION = 0.1
SPLIT_SEED = 42
SPLIT_PROTOCOL = "collection_group_test_subject_activity_sample_validation_90_10"
SUBJECT_GROUPS = (
    (0, 1),
    (2, 3, 4),
    (5, 6, 7),
    (8, 9, 10, 11),
    (12, 13, 14, 15),
    (16, 17),
    (18, 19),
    (20, 21),
    (22, 23, 24),
    (25, 26, 27),
    (28, 29, 30, 31),
    (32, 33, 34, 35),
    (36, 37),
    (38, 39),
    (40, 41),
    (42, 43, 44),
    (45, 46, 47),
    (48, 49, 50, 51),
    (52, 53, 54, 55),
)
SPLIT_FIELDS = MANIFEST_FIELDS + (
    "split",
    "split_protocol",
    "outer_test_subjects",
    "validation_fraction",
    "validation_unit",
    "split_seed",
)


def environment_group(domain: int) -> tuple[int, ...]:
    if 0 <= domain <= 15:
        return tuple(range(16))
    if 16 <= domain <= 35:
        return tuple(range(16, 36))
    if 36 <= domain <= 55:
        return tuple(range(36, 56))
    raise ValueError("domain must be between 0 and 55")


def collection_group(domain: int) -> tuple[int, ...]:
    for group in SUBJECT_GROUPS:
        if domain in group:
            return group
    raise ValueError("domain must be between 0 and 55")


def group_name(group: tuple[int, ...]) -> str:
    return "_".join(str(subject) for subject in group)


def _select_validation_indices(
    rows: list[dict[str, str]],
    test_group: tuple[int, ...],
    validation_fraction: float,
    seed: int,
) -> set[int]:
    """Select complete samples per source subject and activity for validation."""
    test_subjects = set(test_group)
    strata: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        subject = int(row["domain"])
        if subject not in test_subjects:
            strata[(subject, int(row["label"]))].append(index)

    validation_indices = set()
    for (subject, label), indices in sorted(strata.items()):
        ordered = sorted(indices, key=lambda index: rows[index]["sample_id"])
        random.Random(
            f"{seed}:{group_name(test_group)}:{subject}:{label}"
        ).shuffle(ordered)
        # A few valid subject/activity strata contain only one sample. Keep
        # those in training because they cannot occur in both development sets.
        validation_count = min(
            len(ordered) - 1,
            max(1, round(len(ordered) * validation_fraction)),
        )
        validation_indices.update(ordered[:validation_count])
    return validation_indices


def read_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty NFS-Fi manifest: {path}")
    return rows


def assign_fold(
    rows: list[dict[str, str]],
    test_subject: int,
    *,
    validation_fraction: float = VALIDATION_FRACTION,
    seed: int = SPLIT_SEED,
) -> list[dict[str, str]]:
    """Hold out one collection group and split source samples about 90/10."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    test_group = collection_group(test_subject)
    available = {int(row["domain"]) for row in rows}
    missing = set(range(56)) - available
    if missing:
        raise ValueError(f"Manifest misses subjects: {sorted(missing)}")
    validation_indices = _select_validation_indices(
        rows, test_group, validation_fraction, seed
    )
    test_subjects = set(test_group)
    test_label = ";".join(str(value) for value in test_group)
    result = []
    for index, row in enumerate(rows):
        subject = int(row["domain"])
        split = (
            "test"
            if subject in test_subjects
            else "validation"
            if index in validation_indices
            else "train"
        )
        assigned = dict(row)
        assigned.update(
            {
                "split": split,
                "split_protocol": SPLIT_PROTOCOL,
                "outer_test_subjects": test_label,
                "validation_fraction": validation_fraction,
                "validation_unit": "complete_activity_sample_within_subject",
                "split_seed": seed,
            }
        )
        result.append(assigned)
    for split in ("train", "validation", "test"):
        if not any(row["split"] == split for row in result):
            raise ValueError(f"Fold {test_label} has no {split} samples")
    return result


def write_fold(rows: list[dict[str, str]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SPLIT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    return path


def create_folds(
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    test_subjects: tuple[int, ...] = tuple(range(56)),
) -> list[Path]:
    rows = read_rows(manifest_path)
    groups = []
    for subject in test_subjects:
        group = collection_group(subject)
        if group not in groups:
            groups.append(group)
    outputs = []
    for group in groups:
        fold = assign_fold(rows, group[0])
        outputs.append(
            write_fold(
                fold,
                Path(output_dir) / f"fold_test_group_{group_name(group)}.csv",
            )
        )
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--test-subjects", type=int, nargs="+", default=list(range(56)))
    args = parser.parse_args()
    outputs = create_folds(
        args.manifest, args.output_dir, tuple(args.test_subjects)
    )
    print(f"Saved {len(outputs)} NFS-Fi group folds to: {args.output_dir}")


if __name__ == "__main__":
    main()
