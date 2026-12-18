from collections import Counter

from src.data.nfs_fi.splitting import SUBJECT_GROUPS, environment_group
from src.data.nfs_fi.stratified_splitting import assign_fold, stratified_test_groups


def _rows() -> list[dict[str, str]]:
    rows = []
    for subject in range(56):
        for label in range(2):
            for sample in range(3):
                rows.append(
                    {
                        "sample_id": f"domain={subject}|label={label}|sample={sample}",
                        "domain": str(subject),
                        "label": str(label),
                    }
                )
    return rows


def test_stratified_folds_hold_out_every_subject_once_and_cover_environments() -> None:
    rows = _rows()
    folds = stratified_test_groups(rows)

    assert len(folds) == 5
    held_out = Counter(subject for fold in folds for group in fold for subject in group)
    assert held_out == Counter({subject: 1 for subject in range(56)})
    for fold in folds:
        assert {environment_group(group[0])[0] for group in fold} == {0, 16, 36}


def test_stratified_fold_keeps_collection_groups_and_test_subjects_disjoint() -> None:
    rows = _rows()
    groups = stratified_test_groups(rows)[0]
    assigned = assign_fold(rows, groups, 0)
    splits_by_subject = {
        subject: {row["split"] for row in assigned if int(row["domain"]) == subject}
        for subject in range(56)
    }
    test_subjects = {subject for group in groups for subject in group}

    assert all(splits_by_subject[subject] == {"test"} for subject in test_subjects)
    assert all(
        splits_by_subject[subject] == {"train", "validation"}
        for subject in set(range(56)) - test_subjects
    )
    for group in SUBJECT_GROUPS:
        group_splits = {split for subject in group for split in splits_by_subject[subject]}
        assert group_splits == ({"test"} if set(group) <= test_subjects else {"train", "validation"})
