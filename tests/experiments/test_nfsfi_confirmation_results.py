import json

import pytest

from src.experiments.nfsfi_confirmation_results import summarize_confirmation_runs


CASES = [("gru", "gru", "no_embedding"), ("cfc_real", "cfc", "no_embedding"),
         ("cfc_constant", "cfc", "no_embedding_constant")]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def test_partial_summary_preserves_pretraining_choice_and_pairs_equal_seeds(tmp_path):
    def folder(seed, name):
        return tmp_path / f"seed_{seed}" / name

    history = [
        {"phase": "pretraining", "epoch": 1, "val_loss": .8},
        {"phase": "pretraining", "epoch": 2, "val_loss": .4},
        {"phase": "pretraining", "epoch": 3, "val_loss": .4},
        {"phase": "finetuning", "epoch": 4, "val_loss": .1},
    ]
    for seed, name, accuracy in [
        (10, "cfc_real", .9), (10, "cfc_constant", .7),
        (11, "cfc_real", .6), (11, "cfc_constant", .7), (12, "gru", .4),
    ]:
        save(folder(seed, name) / "results.json", {
            "test_accuracy": accuracy, "test_macro_f1": accuracy - .1,
        })
        save(folder(seed, name) / "history.json", history)
    assert summarize_confirmation_runs(tmp_path, CASES, folder, save) == 5
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["planned"] == 9
    assert [row["seed"] for row in summary["paired_real_minus_constant"]] == [10, 11]
    assert all(row["pretraining"]["epoch"] == 2 for row in summary["results"])
    assert all(row["reused"] == (row["seed"] == 10) for row in summary["results"])
    group = summary["per_condition"]["cfc_real"]["test_accuracy"]
    assert group["mean"] == pytest.approx(.75)
    assert group["sample_std"] == pytest.approx(.3 / 2 ** .5)
    assert summary["per_condition"]["gru"]["test_accuracy"]["sample_std"] is None
    paired = summary["paired_difference_summary"]["test_accuracy"]
    assert paired["n"] == 2
    assert paired["mean"] == pytest.approx(.05)
    assert paired["sample_std"] == pytest.approx(.3 / 2 ** .5)


def test_empty_summary_contains_no_invented_scores(tmp_path):
    assert summarize_confirmation_runs(
        tmp_path, CASES, lambda seed, name: tmp_path / f"{seed}_{name}", save,
    ) == 0
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["per_condition"] == {}
    assert summary["paired_real_minus_constant"] == []
    assert summary["paired_difference_summary"] == {}


@pytest.mark.parametrize("history", [None, [{"phase": "finetuning", "val_loss": .1}]])
def test_existing_result_requires_pretraining_evidence(tmp_path, history):
    folder = tmp_path / "run"
    save(folder / "results.json", {"test_accuracy": .8, "test_macro_f1": .7})
    if history is not None:
        save(folder / "history.json", history)
    with pytest.raises(FileNotFoundError if history is None else ValueError):
        summarize_confirmation_runs(tmp_path, CASES, lambda seed, name: folder, save)
    assert not (tmp_path / "summary.json").exists()
