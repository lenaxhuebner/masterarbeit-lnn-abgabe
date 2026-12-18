from pathlib import Path

import pytest

from src.experiments.ehunam import run as ehunam_run


def _seed_summary(
    test_f1: float,
    test_accuracy: float,
    test_loss: float,
) -> dict[str, object]:
    return {
        "model_name": "lstm",
        "test_f1_macro_mean": test_f1,
        "test_accuracy_mean": test_accuracy,
        "test_loss_mean": test_loss,
        "train_accuracy_at_best_epoch_mean": 0.7,
        "max_train_accuracy_mean": 0.8,
        "final_train_accuracy_mean": 0.75,
        "best_checkpoint_train_accuracy_mean": 0.72,
        "best_val_f1_macro_mean": 0.4,
        "best_val_accuracy_mean": 0.5,
        "best_val_loss_mean": 1.2,
        "best_epoch_median": 10.0,
    }


def test_loso_aggregation_weights_test_subjects_equally() -> None:
    aggregate = ehunam_run.aggregate_loso_results(
        {
            "a": _seed_summary(0.3, 0.4, 1.5),
            "b": _seed_summary(0.7, 0.8, 0.5),
        }
    )

    model = aggregate["models"]["lstm"]
    assert model["test_f1_macro_mean"] == pytest.approx(0.5)
    assert model["test_f1_macro_median"] == pytest.approx(0.5)
    assert model["test_accuracy_mean"] == pytest.approx(0.6)
    assert model["test_loss_mean"] == pytest.approx(1.0)
    assert model["train_accuracy_at_best_epoch_mean"] == pytest.approx(0.7)
    assert model["max_train_accuracy_mean"] == pytest.approx(0.8)
    assert model["final_train_accuracy_mean"] == pytest.approx(0.75)
    assert model["best_checkpoint_train_accuracy_mean"] == pytest.approx(0.72)
    assert aggregate["test_evaluated"] is True


def test_loso_runner_uses_every_subject_and_forces_test_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()
    for subject in ehunam_run.DEFAULT_LOSO_SUBJECTS:
        (manifest_dir / f"fold_test_{subject}.csv").touch()

    calls = []

    def fake_run_config(**kwargs):
        calls.append(kwargs)
        return _seed_summary(0.5, 0.6, 1.0)

    monkeypatch.setattr(ehunam_run, "_run_config", fake_run_config)
    results_dir = tmp_path / "results"

    aggregate = ehunam_run.run_loso(
        settings_path="settings.json",
        manifest_dir=manifest_dir,
        results_dir=results_dir,
    )

    assert len(calls) == 7
    assert all(call["evaluate_test"] is True for call in calls)
    assert {
        Path(call["dataset_path"]).stem.removeprefix("fold_test_")
        for call in calls
    } == set(ehunam_run.DEFAULT_LOSO_SUBJECTS)
    assert aggregate["test_subjects"] == list(ehunam_run.DEFAULT_LOSO_SUBJECTS)
    assert (results_dir / "loso_summary.json").exists()
    assert (results_dir / "loso_folds.csv").exists()


def test_loso_runner_can_run_one_test_subject(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()
    (manifest_dir / "fold_test_f.csv").touch()
    calls = []

    def fake_run_config(**kwargs):
        calls.append(kwargs)
        return _seed_summary(0.5, 0.6, 1.0)

    monkeypatch.setattr(ehunam_run, "_run_config", fake_run_config)

    aggregate = ehunam_run.run_loso(
        settings_path="settings.json",
        manifest_dir=manifest_dir,
        results_dir=tmp_path / "results",
        test_subjects=("f",),
    )

    assert len(calls) == 1
    assert Path(calls[0]["dataset_path"]).name == "fold_test_f.csv"
    assert calls[0]["evaluate_test"] is True
    assert aggregate["test_subjects"] == ["f"]


def test_loso_runner_can_run_selected_subjects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()
    for subject in ("a", "d", "f"):
        (manifest_dir / f"fold_test_{subject}.csv").touch()
    calls = []

    def fake_run_config(**kwargs):
        calls.append(kwargs)
        return _seed_summary(0.5, 0.6, 1.0)

    monkeypatch.setattr(ehunam_run, "_run_config", fake_run_config)
    aggregate = ehunam_run.run_loso(
        settings_path="settings.json",
        manifest_dir=manifest_dir,
        results_dir=tmp_path / "results",
        test_subjects=("a", "d", "f"),
    )

    assert len(calls) == 3
    assert aggregate["test_subjects"] == ["a", "d", "f"]
