from collections import defaultdict

import pytest

from src.data.ehunam.loso import (
    DEFAULT_SUBJECTS,
    SPLIT_PROTOCOL,
    assign_loso_fold,
    create_loso_folds,
)


def _rows() -> list[dict[str, str]]:
    rows = []
    for subject in DEFAULT_SUBJECTS:
        for index in range(5):
            group = f"recording-{subject}-{index}"
            for receiver in ("1", "2"):
                rows.append(
                    {
                        "window_id": f"{group}-rx{receiver}",
                        "recording_group_id": group,
                        "subject": subject,
                        "activity": "W",
                        "receiver": receiver,
                        "split": "old",
                    }
                )
    return rows


def test_loso_fold_holds_out_one_subject_and_splits_recordings_80_20() -> None:
    rows = assign_loso_fold(_rows(), "a", validation_fraction=0.2, split_seed=7)

    split_groups: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        split_groups[row["split"]].add(row["recording_group_id"])

    assert {row["subject"] for row in rows if row["split"] == "test"} == {"a"}
    assert len(split_groups["test"]) == 5
    assert len(split_groups["validation"]) == 6
    assert len(split_groups["train"]) == 24
    assert all(row["split_protocol"] == SPLIT_PROTOCOL for row in rows)

    assignments: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        assignments[row["recording_group_id"]].add(row["split"])
    assert all(len(splits) == 1 for splits in assignments.values())


def test_loso_split_is_reproducible() -> None:
    first = assign_loso_fold(_rows(), "c", split_seed=42)
    second = assign_loso_fold(_rows(), "c", split_seed=42)

    assert [row["split"] for row in first] == [row["split"] for row in second]


def test_loso_creates_one_outer_fold_per_subject() -> None:
    folds = create_loso_folds(_rows())

    assert tuple(folds) == DEFAULT_SUBJECTS
    for test_subject, rows in folds.items():
        assert {row["subject"] for row in rows if row["split"] == "test"} == {
            test_subject
        }


def test_loso_rejects_unknown_test_subject() -> None:
    with pytest.raises(ValueError, match="Unknown test subject"):
        assign_loso_fold(_rows(), "x")
