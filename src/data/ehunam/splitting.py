"""Shared manifest and leakage checks for EHUNAM split protocols."""

import csv
from collections import defaultdict
from pathlib import Path


REQUIRED_FIELDS = frozenset({"recording_group_id", "subject", "activity"})


def read_manifest(path: str | Path) -> tuple[list[dict[str, str]], list[str]]:
    """Read a CSV manifest and retain its original column order."""
    path = Path(path)
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = REQUIRED_FIELDS.difference(fieldnames)
        if missing:
            raise ValueError(
                f"Manifest {path} is missing columns: "
                + ", ".join(sorted(missing))
            )
        return list(reader), fieldnames


def recording_group_metadata(
    rows: list[dict[str, str]],
) -> dict[str, tuple[str, str]]:
    """Return one subject/activity pair for every physical recording."""
    values: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for row in rows:
        values[row["recording_group_id"]].add(
            (row["subject"], row["activity"])
        )
    inconsistent = {
        group: metadata for group, metadata in values.items() if len(metadata) != 1
    }
    if inconsistent:
        group, metadata = next(iter(inconsistent.items()))
        raise ValueError(
            f"Recording group {group!r} has inconsistent metadata: {metadata}"
        )
    return {group: next(iter(metadata)) for group, metadata in values.items()}


def validate_split_integrity(
    rows: list[dict[str, str]],
    *,
    allow_train_validation_subject_overlap: bool = False,
) -> None:
    """Reject forbidden subject or receiver-group leakage between splits."""
    subject_splits: dict[str, set[str]] = defaultdict(set)
    group_splits: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        subject_splits[row["subject"]].add(row["split"])
        group_splits[row["recording_group_id"]].add(row["split"])

    if allow_train_validation_subject_overlap:
        leaking_subjects = {
            subject: splits
            for subject, splits in subject_splits.items()
            if "test" in splits and len(splits) > 1
        }
    else:
        leaking_subjects = {
            subject: splits
            for subject, splits in subject_splits.items()
            if len(splits) > 1
        }
    if leaking_subjects:
        raise ValueError(f"Subjects occur in multiple splits: {leaking_subjects}")

    leaking_groups = {
        group: splits for group, splits in group_splits.items() if len(splits) > 1
    }
    if leaking_groups:
        raise ValueError(f"Recording groups occur in multiple splits: {leaking_groups}")


def write_split_manifest(
    rows: list[dict[str, str]], fieldnames: list[str], output_path: str | Path
) -> Path:
    """Write split assignments without changing the source manifest."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    extra_fields = sorted(
        set().union(*(row.keys() for row in rows)).difference(fieldnames, {"split"})
    )
    output_fields = (
        [field for field in fieldnames if field != "split"]
        + ["split"]
        + extra_fields
    )
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_fields)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def split_summary(rows: list[dict[str, str]]) -> list[str]:
    """Return compact, deterministic summary lines for the command line."""
    lines = []
    for split in ("train", "validation", "test"):
        selected = [row for row in rows if row["split"] == split]
        subjects = sorted({row["subject"] for row in selected})
        groups = {row["recording_group_id"] for row in selected}
        class_groups = {
            activity: len(
                {
                    row["recording_group_id"]
                    for row in selected
                    if row["activity"] == activity
                }
            )
            for activity in sorted({row["activity"] for row in selected})
        }
        lines.append(
            f"{split}: subjects={','.join(subjects)}, files={len(selected)}, "
            f"groups={len(groups)}, groups_per_class={class_groups}"
        )
    return lines
