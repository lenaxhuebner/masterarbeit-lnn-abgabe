from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.experiments.runner import (
    make_random_split_bundle,
    run_experiment,
    run_multiple_seeds,
)
from src.experiments.toy.run import load_toy_experiment_dataset


class TinySequenceDataset(Dataset):
    def __init__(self) -> None:
        generator = torch.Generator().manual_seed(7)
        self.signals = torch.randn(30, 5, 6, generator=generator)
        self.delta_times = torch.full((30, 5), 0.1)
        self.labels = np.tile(np.arange(3), 10)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "signals": self.signals[index],
            "delta_times": self.delta_times[index],
            "length": torch.tensor(5),
            "label": torch.tensor(self.labels[index], dtype=torch.long),
        }


def load_tiny_dataset(dataset_path: str | Path, seed: int):
    dataset = TinySequenceDataset()
    return make_random_split_bundle(
        dataset=dataset,
        labels=dataset.labels,
        dataset_path=dataset_path,
        seed=seed,
        input_size=6,
        num_classes=3,
        dataset_variant="tiny",
        sequence_lengths=np.full(len(dataset), 5),
    )


def test_shared_runner_accepts_dataset_loader(tmp_path: Path) -> None:
    summary = run_experiment(
        model_name="lstm",
        dataset_path="virtual-dataset",
        results_dir=tmp_path,
        batch_size=8,
        epochs=1,
        hidden_size=4,
        num_layers=1,
        dataset_loader=load_tiny_dataset,
    )

    assert summary["dataset_variant"] == "tiny"
    assert summary["input_size"] == 6
    assert summary["num_classes"] == 3
    assert summary["epochs_completed"] == 1
    assert 0.0 <= summary["train_accuracy_at_best_epoch"] <= 1.0
    assert 0.0 <= summary["max_train_accuracy"] <= 1.0
    assert 0.0 <= summary["final_train_accuracy"] <= 1.0
    assert 0.0 <= summary["best_checkpoint_train_accuracy"] <= 1.0
    assert Path(summary["checkpoint_path"]).exists()


def test_shared_runner_can_skip_test_evaluation(tmp_path: Path) -> None:
    summary = run_experiment(
        model_name="lstm",
        dataset_path="virtual-dataset",
        results_dir=tmp_path,
        batch_size=8,
        epochs=1,
        hidden_size=4,
        num_layers=1,
        evaluate_test=False,
        dataset_loader=load_tiny_dataset,
    )

    assert summary["evaluate_test"] is False
    assert summary["test_loss"] is None
    assert summary["test_accuracy"] is None
    assert summary["test_f1_macro"] is None


def test_overfit_diagnostic_validates_on_small_training_subset(
    tmp_path: Path,
) -> None:
    summary = run_experiment(
        model_name="lstm",
        dataset_path="virtual-dataset",
        results_dir=tmp_path,
        batch_size=8,
        epochs=1,
        hidden_size=4,
        num_layers=1,
        training_data_fraction=0.5,
        validation_on_training_subset=True,
        evaluate_test=False,
        dataset_loader=load_tiny_dataset,
    )

    assert summary["validation_on_training_subset"] is True
    assert summary["split_sizes"]["val"] == summary["split_sizes"]["train"]


def test_shared_runner_supports_length_bucketing(tmp_path: Path) -> None:
    summary = run_experiment(
        model_name="lstm",
        dataset_path="virtual-dataset",
        results_dir=tmp_path,
        batch_size=8,
        epochs=1,
        hidden_size=4,
        num_layers=1,
        evaluate_test=False,
        length_bucketing=True,
        length_bucket_size_multiplier=3,
        dataset_loader=load_tiny_dataset,
    )

    assert summary["length_bucketing"] is True
    assert summary["length_bucket_size_multiplier"] == 3
    assert summary["training_elapsed_seconds"] > 0
    assert summary["epoch_seconds_mean"] > 0


def test_shared_runner_forwards_lstm_dropout(tmp_path: Path) -> None:
    summary = run_experiment(
        model_name="lstm",
        dataset_path="virtual-dataset",
        results_dir=tmp_path,
        batch_size=8,
        epochs=1,
        hidden_size=4,
        num_layers=2,
        temporal_dropout=0.2,
        evaluate_test=False,
        dataset_loader=load_tiny_dataset,
    )

    assert summary["temporal_dropout"] == 0.2


def test_shared_runner_supports_weight_decay_and_lr_scheduler(
    tmp_path: Path,
) -> None:
    summary = run_experiment(
        model_name="lstm",
        dataset_path="virtual-dataset",
        results_dir=tmp_path,
        batch_size=8,
        epochs=2,
        hidden_size=4,
        num_layers=1,
        weight_decay=1e-4,
        lr_scheduler="reduce_on_plateau",
        lr_scheduler_factor=0.5,
        lr_scheduler_patience=0,
        min_learning_rate=1e-5,
        evaluate_test=False,
        dataset_loader=load_tiny_dataset,
    )

    assert summary["weight_decay"] == 1e-4
    assert summary["lr_scheduler"] == "reduce_on_plateau"
    assert summary["lr_scheduler_factor"] == 0.5
    assert summary["lr_scheduler_patience"] == 0
    assert summary["min_learning_rate"] == 1e-5


def test_shared_runner_supports_training_split_weighted_cross_entropy(
    tmp_path: Path,
) -> None:
    summary = run_experiment(
        model_name="lstm",
        dataset_path="virtual-dataset",
        results_dir=tmp_path,
        batch_size=8,
        epochs=1,
        hidden_size=4,
        num_layers=1,
        loss_name="weighted_cross_entropy",
        evaluate_test=False,
        dataset_loader=load_tiny_dataset,
    )

    assert summary["loss_name"] == "weighted_cross_entropy"
    assert len(summary["class_weights"]) == 3
    assert all(weight > 0.0 for weight in summary["class_weights"])


def test_shared_runner_supports_sqrt_training_split_weighted_cross_entropy(
    tmp_path: Path,
) -> None:
    summary = run_experiment(
        model_name="lstm",
        dataset_path="virtual-dataset",
        results_dir=tmp_path,
        batch_size=8,
        epochs=1,
        hidden_size=4,
        num_layers=1,
        loss_name="sqrt_weighted_cross_entropy",
        evaluate_test=False,
        dataset_loader=load_tiny_dataset,
    )

    assert summary["loss_name"] == "sqrt_weighted_cross_entropy"
    assert len(summary["class_weights"]) == 3
    assert all(weight > 0.0 for weight in summary["class_weights"])


def test_shared_runner_supports_cosine_annealing(tmp_path: Path) -> None:
    summary = run_experiment(
        model_name="lstm",
        dataset_path="virtual-dataset",
        results_dir=tmp_path,
        batch_size=8,
        epochs=2,
        learning_rate=1e-3,
        hidden_size=4,
        num_layers=1,
        lr_scheduler="cosine_annealing",
        lr_scheduler_t_max=2,
        min_learning_rate=1e-5,
        evaluate_test=False,
        dataset_loader=load_tiny_dataset,
    )

    assert summary["lr_scheduler"] == "cosine_annealing"
    assert summary["lr_scheduler_t_max"] == 2
    assert summary["min_learning_rate"] == 1e-5


def test_multi_seed_summary_can_skip_test_evaluation(tmp_path: Path) -> None:
    summary = run_multiple_seeds(
        seeds=(1,),
        model_name="lstm",
        dataset_path="virtual-dataset",
        results_dir=tmp_path,
        batch_size=8,
        epochs=1,
        hidden_size=4,
        num_layers=1,
        evaluate_test=False,
        dataset_loader=load_tiny_dataset,
    )

    assert summary["evaluate_test"] is False
    assert summary["test_accuracy_mean"] is None
    assert summary["test_f1_macro_mean"] is None
    assert summary["test_loss_mean"] is None
    assert "best_val_loss_mean" in summary
    assert "best_epoch_median" in summary
    assert "train_accuracy_at_best_epoch_mean" in summary
    assert "max_train_accuracy_mean" in summary
    assert "final_train_accuracy_mean" in summary
    assert "best_checkpoint_train_accuracy_mean" in summary
    assert "max_val_f1_macro_mean" in summary
    assert "best_f1_epoch_median" in summary
    assert "best_f1_checkpoint_train_accuracy_mean" in summary
    assert Path(summary["runs"][0]["best_f1_checkpoint_path"]).exists()


def test_toy_adapter_preserves_stored_splits(tmp_path: Path) -> None:
    dataset_path = tmp_path / "toy.npz"
    n_samples, sequence_length, channels = 12, 4, 6
    assignments = np.array(
        ["train"] * 6 + ["validation"] * 3 + ["test"] * 3
    )
    np.savez(
        dataset_path,
        times=np.tile(np.arange(sequence_length), (n_samples, 1)),
        delta_times=np.full((n_samples, sequence_length), 0.1),
        signals=np.zeros((n_samples, sequence_length, channels)),
        labels=np.tile(np.arange(6), 2),
        lengths=np.full(n_samples, sequence_length),
        channel_names=np.array([f"channel_{index}" for index in range(channels)]),
        sampling_mode=np.array("stored_test"),
        noise_std=np.array(0.3),
        split_assignments=assignments,
    )

    bundle = load_toy_experiment_dataset(dataset_path, seed=123)

    assert bundle.split_strategy == "stored_group_split"
    assert bundle.dataset_variant == "stored_test"
    assert bundle.input_size == channels
    assert bundle.num_classes == 6
    assert bundle.metadata["noise_std"] == 0.3
    assert np.array_equal(bundle.train_indices, np.arange(6))
    assert np.array_equal(bundle.validation_indices, np.arange(6, 9))
    assert np.array_equal(bundle.test_indices, np.arange(9, 12))
