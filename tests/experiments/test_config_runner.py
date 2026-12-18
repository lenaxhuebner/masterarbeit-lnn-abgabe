from pathlib import Path
import json

from src.experiments.config_runner import run_config


def fake_multi_seed_runner(**settings):
    return {
        "model_name": settings["model_name"],
        "trainable_parameters": 100,
        "received_settings": settings,
    }


def write_json(path: Path, content: dict[str, object]) -> Path:
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def test_run_config_detects_single_model_settings(tmp_path: Path) -> None:
    settings_path = write_json(
        tmp_path / "single.json",
        {
            "model_name": "lstm",
            "dataset_path": "dataset.npz",
            "results_dir": "results/test",
            "seeds": [1],
            "batch_size": 4,
            "epochs": 2,
            "learning_rate": 0.001,
            "hidden_size": 8,
            "num_layers": 1,
            "activation": "lstm_internal",
        },
    )

    result = run_config(settings_path, fake_multi_seed_runner)

    assert result["model_name"] == "lstm"
    assert result["received_settings"]["dataset_path"] == "dataset.npz"


def test_run_config_forwards_encoder_settings(tmp_path: Path) -> None:
    settings_path = write_json(
        tmp_path / "encoded.json",
        {
            "model_name": "lstm",
            "dataset_path": "windows.csv",
            "results_dir": "results/ehunam",
            "seeds": [1],
            "batch_size": 4,
            "epochs": 2,
            "learning_rate": 0.001,
            "hidden_size": 8,
            "num_layers": 1,
            "activation": "lstm_internal",
            "encoder_name": "mlp",
            "encoder_output_size": 24,
            "encoder_hidden_size": 48,
            "encoder_dropout": 0.1,
            "encoder_activation": "gelu",
            "encoder_num_layers": 1,
            "encoder_cnn_channels": [12, 24],
            "encoder_cnn_kernel_size": 7,
            "encoder_cnn_pooled_subcarriers": 16,
            "temporal_conv_enabled": True,
            "temporal_conv_kernel_size": 5,
            "temporal_conv_dropout": 0.15,
            "feature_representation": "amplitude_phase_lrt",
            "normalization_path": "normalization/custom.npz",
            "normalization_mode": "recording_minmax",
            "evaluate_test": False,
            "length_bucketing": True,
            "length_bucket_size_multiplier": 12,
            "temporal_dropout": 0.2,
            "lstm_aggregation": "last_attention_max_std",
            "lstm_classifier_hidden_size": 64,
            "lstm_classifier_dropout": 0.1,
            "lstm_bidirectional": True,
            "weight_decay": 0.0001,
            "lr_scheduler": "reduce_on_plateau",
            "lr_scheduler_factor": 0.5,
            "lr_scheduler_patience": 4,
            "min_learning_rate": 0.00001,
            "validation_on_training_subset": True,
        },
    )

    result = run_config(settings_path, fake_multi_seed_runner)

    received = result["received_settings"]
    assert received["encoder_name"] == "mlp"
    assert received["encoder_output_size"] == 24
    assert received["encoder_hidden_size"] == 48
    assert received["encoder_dropout"] == 0.1
    assert received["encoder_activation"] == "gelu"
    assert received["encoder_num_layers"] == 1
    assert received["encoder_cnn_channels"] == [12, 24]
    assert received["encoder_cnn_kernel_size"] == 7
    assert received["encoder_cnn_pooled_subcarriers"] == 16
    assert received["temporal_conv_enabled"] is True
    assert received["temporal_conv_kernel_size"] == 5
    assert received["temporal_conv_dropout"] == 0.15
    assert received["feature_representation"] == "amplitude_phase_lrt"
    assert received["normalization_path"] == "normalization/custom.npz"
    assert received["normalization_mode"] == "recording_minmax"
    assert received["evaluate_test"] is False
    assert received["length_bucketing"] is True
    assert received["length_bucket_size_multiplier"] == 12
    assert received["temporal_dropout"] == 0.2
    assert received["lstm_aggregation"] == "last_attention_max_std"
    assert received["lstm_classifier_hidden_size"] == 64
    assert received["lstm_classifier_dropout"] == 0.1
    assert received["lstm_bidirectional"] is True
    assert received["weight_decay"] == 0.0001
    assert received["lr_scheduler"] == "reduce_on_plateau"
    assert received["lr_scheduler_factor"] == 0.5
    assert received["lr_scheduler_patience"] == 4
    assert received["min_learning_rate"] == 0.00001
    assert received["validation_on_training_subset"] is True


def test_run_config_can_force_test_evaluation_off(tmp_path: Path) -> None:
    settings_path = write_json(
        tmp_path / "test-enabled.json",
        {
            "model_name": "lstm",
            "dataset_path": "windows.csv",
            "results_dir": "results/ehunam",
            "seeds": [1],
            "batch_size": 4,
            "epochs": 2,
            "learning_rate": 0.001,
            "hidden_size": 8,
            "num_layers": 1,
            "activation": "lstm_internal",
            "evaluate_test": True,
        },
    )

    result = run_config(
        settings_path,
        fake_multi_seed_runner,
        evaluate_test=False,
    )

    assert result["received_settings"]["evaluate_test"] is False


def test_run_config_detects_parameter_budget_settings(tmp_path: Path) -> None:
    settings_path = write_json(
        tmp_path / "budget.json",
        {
            "target_parameters": 100,
            "tolerance_fraction": 0.05,
            "dataset_path": "dataset.npz",
            "results_dir": "results/test",
            "seeds": [1],
            "batch_size": 4,
            "epochs": 2,
            "early_stopping_patience": 1,
            "models": [
                {
                    "model_name": "lstm",
                    "trainable_parameters": 100,
                    "learning_rate": 0.001,
                    "hidden_size": 8,
                    "num_layers": 1,
                    "activation": "lstm_internal",
                }
            ],
        },
    )

    result = run_config(settings_path, fake_multi_seed_runner)

    assert list(result) == ["lstm"]
    assert result["lstm"]["trainable_parameters"] == 100
