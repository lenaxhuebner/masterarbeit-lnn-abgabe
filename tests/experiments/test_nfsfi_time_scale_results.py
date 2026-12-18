import json
from pathlib import Path

import pytest

from src.experiments.nfsfi_time_scale_results import (
    select_time_scale_trials,
    summarize_time_scale_trials,
)


MODES = ["real_scaled", "constant_one"]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def search_name(job):
    return job["mode"] + "_lr" + str(job["factor"]).replace(".", "p")


def candidates(output):
    # Reverse factor order deliberately: ties must not favor the first candidate.
    search = [dict(mode=mode, factor=factor) for mode in MODES for factor in [3., 1., .3]]
    for job in search:
        folder = output / "search/seed_10" / search_name(job)
        save(folder / "validation_results.json", {
            "test_evaluated": False, "best_finetuning": {"val_loss": .4},
        })
        save(folder / "config.json", {
            "full_initial_sha256": "full", "common_initial_sha256": "common",
            "splits_sha256": "split", "feature_control": {"mode": "amplitude_difference"},
            "parameter_count": 20,
        })
    return search


def test_selection_uses_validation_loss_then_lower_factor(tmp_path):
    search = candidates(tmp_path)
    best = tmp_path / "search/seed_10/real_scaled_lr1p0/validation_results.json"
    save(best, {"test_evaluated": False, "best_finetuning": {"val_loss": .2}})
    selected = select_time_scale_trials(tmp_path, search, MODES, search_name, save)
    assert selected["real_scaled"]["factor"] == 1.
    assert selected["constant_one"]["factor"] == .3
    assert json.loads((tmp_path / "selection.json").read_text())["locked_before_test"] is True


@pytest.mark.parametrize("violation", ["test_evaluated", "results.json", "test_predictions.npz"])
def test_selection_rejects_test_exposure_before_lock(tmp_path, violation):
    search = candidates(tmp_path)
    folder = tmp_path / "search/seed_10" / search_name(search[0])
    if violation == "test_evaluated":
        save(folder / "validation_results.json", {
            "test_evaluated": True, "best_finetuning": {"val_loss": .1},
        })
    else:
        (folder / violation).touch()
    with pytest.raises(AssertionError):
        select_time_scale_trials(tmp_path, search, MODES, search_name, save)
    assert not (tmp_path / "selection.json").exists()


@pytest.mark.parametrize("key", [
    "full_initial_sha256", "common_initial_sha256", "splits_sha256",
    "feature_control", "parameter_count",
])
def test_selection_rejects_incomparable_candidates(tmp_path, key):
    search = candidates(tmp_path)
    path = tmp_path / "search/seed_10" / search_name(search[-1]) / "config.json"
    config = json.loads(path.read_text())
    config[key] = "different"
    save(path, config)
    with pytest.raises(AssertionError, match=key):
        select_time_scale_trials(tmp_path, search, MODES, search_name, save)
    assert not (tmp_path / "selection.json").exists()


def test_summary_handles_partial_runs_and_pairs_only_matching_seeds(tmp_path):
    assert summarize_time_scale_trials(tmp_path, MODES, save) == 0
    search = candidates(tmp_path)
    selected = select_time_scale_trials(tmp_path, search, MODES, search_name, save)
    for mode, accuracy in [("real_scaled", .9), ("constant_one", .7)]:
        save(Path(selected[mode]["folder"]) / "results.json", {
            "test_accuracy": accuracy, "test_macro_f1": accuracy,
        })
    save(tmp_path / "final/seed_11/real_scaled/results.json", {
        "test_accuracy": .7, "test_macro_f1": .7,
    })
    assert summarize_time_scale_trials(tmp_path, MODES, save) == 3
    summary = json.loads((tmp_path / "summary.json").read_text())
    real = summary["per_condition"]["real_scaled"]["test_accuracy"]
    assert real["mean"] == pytest.approx(.8)
    assert real["sample_std"] == pytest.approx(2 ** .5 * .1)
    assert summary["per_condition"]["constant_one"]["test_accuracy"]["sample_std"] is None
    assert [r["seed"] for r in summary["paired_real_minus_constant"]] == [10]
    assert summary["paired_real_minus_constant"][0]["test_accuracy"] == pytest.approx(.2)
    assert summary["planned"] == 6
