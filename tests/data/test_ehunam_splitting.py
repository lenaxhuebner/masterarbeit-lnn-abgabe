import pytest

from src.data.ehunam.splitting import (
    recording_group_metadata,
    validate_split_integrity,
)


def _row(group: str, subject: str, receiver: str, split: str) -> dict[str, str]:
    return {
        "recording_group_id": group,
        "subject": subject,
        "receiver": receiver,
        "activity": "W",
        "split": split,
    }


def test_recording_metadata_keeps_all_receivers_together() -> None:
    rows = [
        _row("recording-a", "a", "1", "train"),
        _row("recording-a", "a", "2", "train"),
    ]

    assert recording_group_metadata(rows) == {"recording-a": ("a", "W")}


def test_recording_metadata_rejects_multiple_subjects_in_one_group() -> None:
    rows = [
        _row("same-recording", "a", "1", "train"),
        _row("same-recording", "b", "2", "train"),
    ]

    with pytest.raises(ValueError, match="inconsistent metadata"):
        recording_group_metadata(rows)


def test_split_integrity_rejects_recording_group_leakage() -> None:
    rows = [
        _row("same-recording", "a", "1", "train"),
        _row("same-recording", "a", "2", "validation"),
    ]

    with pytest.raises(ValueError, match="Recording groups occur in multiple splits"):
        validate_split_integrity(
            rows, allow_train_validation_subject_overlap=True
        )


def test_loso_integrity_allows_subjects_in_train_and_validation() -> None:
    rows = [
        _row("recording-a-1", "a", "1", "train"),
        _row("recording-a-2", "a", "1", "validation"),
        _row("recording-b", "b", "1", "test"),
    ]

    validate_split_integrity(
        rows, allow_train_validation_subject_overlap=True
    )


def test_loso_integrity_rejects_test_subject_in_training() -> None:
    rows = [
        _row("recording-a-1", "a", "1", "train"),
        _row("recording-a-2", "a", "1", "test"),
    ]

    with pytest.raises(ValueError, match="Subjects occur in multiple splits"):
        validate_split_integrity(
            rows, allow_train_validation_subject_overlap=True
        )
