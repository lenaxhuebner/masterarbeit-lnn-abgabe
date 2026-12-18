"""Environment-stratified cross-subject folds for NFS-Fi."""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

from .preprocessing import DEFAULT_MANIFEST_PATH, MANIFEST_FIELDS
from .splitting import SUBJECT_GROUPS, environment_group, read_rows


DEFAULT_OUTPUT_DIR = Path(
    "data/manifests/nfs_fi/environment_stratified_group_5fold_90_10"
)
N_FOLDS = 5
VALIDATION_FRACTION = 0.1
SPLIT_SEED = 42
SPLIT_PROTOCOL = (
    "environment_stratified_collection_group_5fold_"
    "subject_activity_sample_validation_90_10"
)
SPLIT_FIELDS = MANIFEST_FIELDS + (
    "split",
    "split_protocol",
    "outer_fold",
    "outer_test_subjects",
    "outer_test_environments",
    "validation_fraction",
    "validation_unit",
    "test_split_unit",
    "split_seed",
)


def stratified_test_groups(
    rows: list[dict[str, str]], n_folds: int = N_FOLDS
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """Assign every collection group once while representing all environments."""
    if n_folds <= 1:
        raise ValueError("n_folds must be greater than one")
    sample_counts = Counter(int(row["domain"]) for row in rows)
    groups_by_environment: dict[int, list[tuple[tuple[int, ...], int]]] = defaultdict(list)
    for group in SUBJECT_GROUPS:
        environment = environment_group(group[0])[0]
        groups_by_environment[environment].append(
            (group, sum(sample_counts[subject] for subject in group))
        )
    if any(len(groups) < n_folds for groups in groups_by_environment.values()):
        raise ValueError("Every environment must contain at least n_folds groups")

    folds: list[dict[str, object]] = [
        {"groups": [], "sample_count": 0} for _ in range(n_folds)
    ]
    for environment, groups in sorted(groups_by_environment.items()):
        del environment
        ordered = sorted(groups, key=lambda item: (-item[1], item[0]))
        targets = sorted(
            range(n_folds),
            key=lambda index: (int(folds[index]["sample_count"]), index),
        )
        for (group, count), target in zip(ordered[:n_folds], targets):
            fold_groups = folds[target]["groups"]
            assert isinstance(fold_groups, list)
            fold_groups.append(group)
            folds[target]["sample_count"] = int(folds[target]["sample_count"]) + count
        for group, count in ordered[n_folds:]:
            target = min(
                range(n_folds),
                key=lambda index: (int(folds[index]["sample_count"]), index),
            )
            fold_groups = folds[target]["groups"]
            assert isinstance(fold_groups, list)
            fold_groups.append(group)
            folds[target]["sample_count"] = int(folds[target]["sample_count"]) + count

    return tuple(
        tuple(fold["groups"])  # type: ignore[arg-type]
        for fold in folds
    )


def _validation_indices(
    rows: list[dict[str, str]],
    test_subjects: set[int],
    fold_index: int,
    validation_fraction: float,
    seed: int,
) -> set[int]:
    strata: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        subject = int(row["domain"])
        if subject not in test_subjects:
            strata[(subject, int(row["label"]))].append(index)
    selected: set[int] = set()
    for (subject, label), indices in sorted(strata.items()):
        ordered = sorted(indices, key=lambda index: rows[index]["sample_id"])
        random.Random(f"{seed}:{fold_index}:{subject}:{label}").shuffle(ordered)
        count = min(
            len(ordered) - 1,
            max(1, round(len(ordered) * validation_fraction)),
        )
        selected.update(ordered[:count])
    return selected


def assign_fold(
    rows: list[dict[str, str]],
    test_groups: tuple[tuple[int, ...], ...],
    fold_index: int,
    *,
    validation_fraction: float = VALIDATION_FRACTION,
    seed: int = SPLIT_SEED,
) -> list[dict[str, str]]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    test_subjects = {subject for group in test_groups for subject in group}
    validation_indices = _validation_indices(
        rows, test_subjects, fold_index, validation_fraction, seed
    )
    test_label = ";".join(str(subject) for subject in sorted(test_subjects))
    environments = sorted({environment_group(group[0])[0] for group in test_groups})
    environment_label = ";".join(str(value) for value in environments)
    assigned_rows = []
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
                "outer_fold": str(fold_index),
                "outer_test_subjects": test_label,
                "outer_test_environments": environment_label,
                "validation_fraction": str(validation_fraction),
                "validation_unit": "complete_activity_sample_within_subject",
                "test_split_unit": "simultaneous_collection_group",
                "split_seed": str(seed),
            }
        )
        assigned_rows.append(assigned)
    for split in ("train", "validation", "test"):
        if not any(row["split"] == split for row in assigned_rows):
            raise ValueError(f"Fold {fold_index} has no {split} samples")
    return assigned_rows


def create_folds(
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> list[Path]:
    rows = read_rows(manifest_path)
    fold_groups = stratified_test_groups(rows)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for fold_index, test_groups in enumerate(fold_groups):
        assigned = assign_fold(rows, test_groups, fold_index)
        path = output_dir / f"fold_{fold_index}.csv"
        temporary = path.with_suffix(".csv.tmp")
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=SPLIT_FIELDS)
            writer.writeheader()
            writer.writerows(assigned)
        temporary.replace(path)
        outputs.append(path)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    outputs = create_folds(args.manifest, args.output_dir)
    print(f"Saved {len(outputs)} environment-stratified NFS-Fi folds to: {args.output_dir}")


if __name__ == "__main__":
    main()
