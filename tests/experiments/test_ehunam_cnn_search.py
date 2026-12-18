import json
from pathlib import Path

from src.experiments.ehunam import cnn_search


def _fake_summary(
    channels: tuple[int, ...],
    kernel: int,
    pool: int,
    seeds: tuple[int, ...],
) -> dict[str, object]:
    score = (
        0.3
        + (0.03 if channels == (8, 16) else 0.0)
        + (0.02 if kernel == 3 else 0.0)
        + (0.01 if pool == 4 else 0.0)
    )
    folds = []
    for subject in ("a", "d", "f"):
        folds.append(
            {
                "test_subject": subject,
                "seed_summary": {
                    "trainable_parameters": 1000 + sum(channels),
                    "runs": [
                        {
                            "seed": seed,
                            "test_f1_macro": score,
                            "test_accuracy": score + 0.01,
                        }
                        for seed in seeds
                    ],
                },
            }
        )
    return {
        "models": {
            "lstm": {
                "test_f1_macro_mean": score,
                "test_accuracy_mean": score + 0.01,
                "folds": folds,
            }
        }
    }


def test_staged_search_passes_each_winner_to_the_next_stage(
    tmp_path: Path, monkeypatch
) -> None:
    settings_path = tmp_path / "search.json"
    settings_path.write_text(
        json.dumps(
            {
                "results_dir": str(tmp_path / "results"),
                "test_subjects": ["a", "d", "f"],
                "screening_seed": 1,
                "confirmation_seeds": [2, 3],
                "confirmation_top_k": 2,
                "depth_channel_candidates": [
                    {"name": "one", "channels": [16]},
                    {"name": "two", "channels": [8, 16]},
                ],
                "baseline_kernel_size": 5,
                "baseline_pooled_subcarriers": 8,
                "kernel_sizes": [3, 5, 7],
                "pooled_subcarriers": [4, 8, 16],
                "base_model_settings": {"model_name": "lstm"},
            }
        ),
        encoding="utf-8",
    )
    calls = []

    def fake_run_candidate(**kwargs):
        calls.append(kwargs)
        summary = _fake_summary(
            kwargs["channels"],
            kwargs["kernel_size"],
            kwargs["pooled_subcarriers"],
            kwargs["seeds"],
        )
        return summary, tmp_path / kwargs["phase"]

    monkeypatch.setattr(cnn_search, "_run_candidate", fake_run_candidate)

    result = cnn_search.run_search(settings_path)

    assert result["stage1_winner"]["channels"] == [8, 16]
    assert result["stage2_winner"]["kernel_size"] == 3
    assert result["winner"]["pooled_subcarriers"] == 4
    assert result["winner"]["combined_seeds"] == [1, 2, 3]
    screening_calls = [call for call in calls if call["phase"] == "screening"]
    confirmation_calls = [call for call in calls if call["phase"] == "confirmation"]
    assert len(screening_calls) == 6
    assert len(confirmation_calls) == 2
    assert all(call["seeds"] == (1,) for call in screening_calls)
    assert all(call["seeds"] == (2, 3) for call in confirmation_calls)
    assert (tmp_path / "results" / "cnn_search_summary.json").exists()
