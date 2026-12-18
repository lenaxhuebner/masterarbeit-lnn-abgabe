"""NFS-Fi adapter for the shared encoded temporal-model runner."""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from torch import nn

from src.data.nfs_fi.dataset import NFSFiDataset, collate_nfs_fi_samples
from src.data.nfs_fi.normalization import normalization_path_for_manifest
from src.experiments.config_runner import run_config as _run_config
from src.experiments.ehunam.run import build_ehunam_model
from src.experiments.runner import ExperimentDatasetBundle


DEFAULT_DATASET_PATH = Path(
    "data/manifests/nfs_fi/group_test_sample_validation_90_10/"
    "fold_test_group_36_37.csv"
)
DEFAULT_RESULTS_DIR = Path("results/nfs_fi/runs")


def load_nfs_fi_experiment_dataset(
    dataset_path: str | Path, seed: int, normalization_path: str | Path | None = None
) -> ExperimentDatasetBundle:
    del seed
    normalization = (
        Path(normalization_path)
        if normalization_path is not None
        else normalization_path_for_manifest(dataset_path)
    )
    dataset = NFSFiDataset(dataset_path, normalization_path=normalization)
    assignments = dataset.split_assignments
    protocols = {row.get("split_protocol", "") for row in dataset.rows}
    if len(protocols) != 1:
        raise ValueError(f"NFS-Fi manifest contains multiple split protocols: {protocols}")
    split_protocol = protocols.pop()
    return ExperimentDatasetBundle(
        dataset=dataset,
        labels=dataset.labels,
        train_indices=np.flatnonzero(assignments == "train"),
        validation_indices=np.flatnonzero(assignments == "validation"),
        test_indices=np.flatnonzero(assignments == "test"),
        dataset_variant="nfs_fi_ratio_features_irregular_native_traffic",
        split_strategy=split_protocol,
        input_size=dataset.input_size,
        num_classes=dataset.num_classes,
        sequence_lengths=dataset.sequence_lengths,
        collate_fn=collate_nfs_fi_samples,
        metadata={
            "feature_representation": "rssi_log_amplitude_phase_ratio",
            "temporal_interpolation": False,
            "time_embedding_in_signals": False,
            "normalization": "train_split_per_feature_standardization",
            "normalization_path": str(normalization),
            "outer_test_subjects": dataset.rows[0].get("outer_test_subjects"),
            "validation_fraction": float(
                dataset.rows[0].get("validation_fraction", 0.1)
            ),
            "validation_unit": dataset.rows[0].get("validation_unit"),
            "outer_test_environments": dataset.rows[0].get(
                "outer_test_environments"
            ),
            "test_split_unit": dataset.rows[0].get(
                "test_split_unit", "simultaneous_collection_group"
            ),
        },
    )


def _bind(kwargs: dict[str, Any]) -> None:
    normalization_path = kwargs.pop("normalization_path", None)
    encoder_name = str(kwargs.pop("encoder_name", "mlp"))
    if encoder_name != "mlp":
        raise ValueError("The initial NFS-Fi adapter supports encoder_name='mlp'")
    encoder_output_size = int(kwargs.pop("encoder_output_size", 32))
    encoder_hidden_size = int(kwargs.pop("encoder_hidden_size", 64))
    encoder_dropout = float(kwargs.pop("encoder_dropout", 0.0))
    encoder_activation = str(kwargs.pop("encoder_activation", "gelu"))
    encoder_num_layers = int(kwargs.pop("encoder_num_layers", 2))

    def dataset_loader(path: str | Path, seed: int) -> ExperimentDatasetBundle:
        return load_nfs_fi_experiment_dataset(path, seed, normalization_path)

    def model_factory(**settings: Any) -> nn.Module:
        return build_ehunam_model(
            encoder_name="mlp",
            encoder_output_size=encoder_output_size,
            encoder_hidden_size=encoder_hidden_size,
            encoder_dropout=encoder_dropout,
            encoder_activation=encoder_activation,
            encoder_num_layers=encoder_num_layers,
            **settings,
        )

    kwargs["dataset_loader"] = dataset_loader
    kwargs["model_factory"] = model_factory


def run_multiple_seeds(*args: Any, **kwargs: Any) -> dict[str, object]:
    from src.experiments.runner import run_multiple_seeds as shared_runner

    _bind(kwargs)
    return shared_runner(*args, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument(
        "--no-test", dest="evaluate_test", action="store_false", default=None
    )
    args = parser.parse_args()
    _run_config(
        settings_path=args.settings,
        run_multiple_seeds=run_multiple_seeds,
        dataset_path=args.dataset,
        results_dir=args.results_dir,
        epochs_override=args.epochs,
        evaluate_test=args.evaluate_test,
    )


if __name__ == "__main__":
    main()
