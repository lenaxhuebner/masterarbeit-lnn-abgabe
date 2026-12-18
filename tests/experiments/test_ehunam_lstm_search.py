import json
from pathlib import Path

from src.experiments.ehunam import lstm_search


def _fake_summary(settings: dict[str, object], seeds: tuple[int, ...]):
    preferred = {
        "encoder_output_size": 64,
        "hidden_size": 64,
        "num_layers": 3,
        "batch_size": 4,
        "learning_rate": 0.0003,
        "temporal_dropout": 0.2,
    }
    score = 0.2 + sum(
        0.02 for key, value in preferred.items() if settings[key] == value
    )
    folds = []
    for subject in ("a", "d", "f"):
        folds.append(
            {
                "test_subject": subject,
                "seed_summary": {
                    "trainable_parameters": 1000 + int(settings["hidden_size"]),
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
                "test_f1_macro_std": 0.01,
                "test_accuracy_mean": score + 0.01,
                "test_loss_mean": 2.0 - score,
                "folds": folds,
            }
        }
    }


def test_staged_lstm_search_passes_winner_to_each_next_stage(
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
                "screening_training_data_fraction": 0.5,
                "confirmation_training_data_fraction": 1.0,
                "encoder_output_sizes": [16, 64],
                "hidden_sizes": [32, 64],
                "num_layers_options": [2, 3],
                "batch_sizes": [4, 8],
                "learning_rates": [0.0003, 0.0007],
                "temporal_dropouts": [0.0, 0.2],
                "base_model_settings": {
                    "model_name": "lstm",
                    "encoder_output_size": 32,
                    "hidden_size": 39,
                    "num_layers": 2,
                    "batch_size": 8,
                    "learning_rate": 0.0007,
                    "temporal_dropout": 0.0,
                },
            }
        ),
        encoding="utf-8",
    )
    calls = []

    def fake_run_candidate(**kwargs):
        calls.append(kwargs)
        summary = _fake_summary(kwargs["candidate_settings"], kwargs["seeds"])
        return summary, tmp_path / kwargs["phase"]

    monkeypatch.setattr(lstm_search, "_run_candidate", fake_run_candidate)

    result = lstm_search.run_search(settings_path)

    assert result["winner"]["settings"] == {
        "encoder_output_size": 64,
        "hidden_size": 64,
        "num_layers": 3,
        "batch_size": 4,
        "learning_rate": 0.0003,
        "temporal_dropout": 0.2,
    }
    screening = [call for call in calls if call["phase"] == "screening"]
    confirmation = [call for call in calls if call["phase"] == "confirmation"]
    assert all(call["seeds"] == (1,) for call in screening)
    assert all(call["training_data_fraction"] == 0.5 for call in screening)
    assert len(confirmation) == 2
    assert all(call["seeds"] == (2, 3) for call in confirmation)
    assert all(call["training_data_fraction"] == 1.0 for call in confirmation)
    assert (tmp_path / "results" / "lstm_search_summary.json").exists()
