"""GJWiFi adapter for the shared encoded temporal-model runner."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from torch import nn

from src.data.gjwifi.dataset import GJWiFiDataset, collate_gjwifi_samples
from src.data.gjwifi.normalization import normalization_path_for_manifest
from src.data.gjwifi.paper_normalization import (
    normalization_path_for_manifest as paper_normalization_path_for_manifest,
)
from src.data.gjwifi.preprocessing import DEFAULT_PROCESSED_ROOT
from src.experiments.config_runner import run_config as _run_config
from src.experiments.ehunam.run import build_ehunam_model
from src.experiments.runner import ExperimentDatasetBundle


DEFAULT_DATASET_PATH = Path(
    "data/manifests/gjwifi/loso_recording_validation_80_20/fold_test_subject_01.csv"
)
DEFAULT_RESULTS_DIR = Path("results/gjwifi/runs")


def load_gjwifi_experiment_dataset(
    dataset_path: str | Path,
    seed: int,
    normalization_path: str | Path | None = None,
    processed_root: str | Path = DEFAULT_PROCESSED_ROOT,
    *,
    normalization_mode: str = "stored",
    packet_loss_rate: float | dict[str, float] = 0.0,
    packet_loss_seed: int | None = None,
    packet_loss_model: str = "iid",
    packet_loss_burst_length: int = 8,
    packet_loss_resample_each_epoch: bool = False,
    packet_loss_rate_choices: dict[str, list[float]] | None = None,
) -> ExperimentDatasetBundle:
    is_paper_variant = "paper_6class" in Path(dataset_path).parts
    if normalization_mode not in {"stored", "recording_minmax", "window_minmax"}:
        raise ValueError(
            "normalization_mode must be 'stored', 'recording_minmax', "
            "or 'window_minmax'"
        )
    normalization = (
        Path(normalization_path)
        if normalization_path is not None
        else (
            paper_normalization_path_for_manifest(dataset_path)
            if is_paper_variant else normalization_path_for_manifest(dataset_path)
        )
    )
    effective_loss_seed = seed if packet_loss_seed is None else packet_loss_seed
    dataset = GJWiFiDataset(
        dataset_path, processed_root=processed_root, normalization_path=normalization,
        normalization_mode=normalization_mode,
        packet_loss_rate=packet_loss_rate, packet_loss_seed=effective_loss_seed,
        packet_loss_model=packet_loss_model, burst_length=packet_loss_burst_length,
        packet_loss_resample_each_epoch=packet_loss_resample_each_epoch,
        packet_loss_rate_choices=packet_loss_rate_choices,
    )
    assignments = dataset.split_assignments
    protocols = {row.get("split_protocol", "") for row in dataset.rows}
    if len(protocols) != 1:
        raise ValueError(f"GJWiFi manifest contains multiple split protocols: {protocols}")
    split_protocol = protocols.pop()
    return ExperimentDatasetBundle(
        dataset=dataset, labels=dataset.labels,
        train_indices=np.flatnonzero(assignments == "train"),
        validation_indices=np.flatnonzero(assignments == "validation"),
        test_indices=np.flatnonzero(assignments == "test"),
        dataset_variant=(
            f"gjwifi_paper_6class_hampel_amplitude_{normalization_mode}"
            if is_paper_variant and normalization_mode != "stored"
            else (
                "gjwifi_paper_6class_hampel_amplitude_minmax"
                if is_paper_variant
                else "gjwifi_log_amplitude_native_timestamps"
            )
        ),
        split_strategy=split_protocol, input_size=dataset.input_size,
        num_classes=dataset.num_classes, sequence_lengths=dataset.sequence_lengths,
        collate_fn=collate_gjwifi_samples,
        metadata={
            "feature_representation": (
                "hampel_filtered_amplitude_3rx_30subcarriers"
                if is_paper_variant else "log1p_amplitude_3rx_30subcarriers"
            ),
            "temporal_interpolation": False,
            "normalization": (
                f"per_{normalization_mode.removesuffix('_minmax')}_per_feature_minmax"
                if normalization_mode in {"recording_minmax", "window_minmax"}
                else (
                    "train_split_per_feature_minmax"
                    if is_paper_variant
                    else "train_split_per_feature_standardization"
                )
            ),
            "normalization_mode": normalization_mode,
            "normalization_path": (
                None if normalization_mode != "stored" else str(normalization)
            ),
            "outer_test_subjects": dataset.rows[0].get("outer_test_subjects"),
            "validation_fraction": float(dataset.rows[0].get("validation_fraction", 0.2)),
            "validation_unit": dataset.rows[0].get("validation_unit"),
            "packet_loss_rate": packet_loss_rate,
            "packet_loss_seed": effective_loss_seed,
            "packet_loss_model": packet_loss_model,
            "packet_loss_burst_length": packet_loss_burst_length,
            "packet_loss_resample_each_epoch": packet_loss_resample_each_epoch,
            "packet_loss_rate_choices": packet_loss_rate_choices,
        },
    )


def _bind(kwargs: dict[str, Any]) -> None:
    normalization_path = kwargs.pop("normalization_path", None)
    normalization_mode = str(kwargs.pop("normalization_mode", "stored"))
    processed_root = Path(kwargs.pop("processed_root", DEFAULT_PROCESSED_ROOT))
    packet_loss_rate = kwargs.pop("packet_loss_rate", 0.0)
    packet_loss_seed_value = kwargs.pop("packet_loss_seed", None)
    packet_loss_seed = None if packet_loss_seed_value is None else int(packet_loss_seed_value)
    packet_loss_model = str(kwargs.pop("packet_loss_model", "iid"))
    packet_loss_burst_length = int(kwargs.pop("packet_loss_burst_length", 8))
    packet_loss_resample_each_epoch = bool(
        kwargs.pop("packet_loss_resample_each_epoch", False)
    )
    packet_loss_rate_choices = kwargs.pop("packet_loss_rate_choices", None)
    encoder_name = str(kwargs.pop("encoder_name", "mlp"))
    if encoder_name not in {"mlp", "cnn"}:
        raise ValueError("The GJWiFi adapter supports encoder_name='mlp' or 'cnn'")
    encoder_output_size = int(kwargs.pop("encoder_output_size", 32))
    encoder_hidden_size = int(kwargs.pop("encoder_hidden_size", 64))
    encoder_dropout = float(kwargs.pop("encoder_dropout", 0.0))
    encoder_activation = str(kwargs.pop("encoder_activation", "gelu"))
    encoder_num_layers = int(kwargs.pop("encoder_num_layers", 2))
    encoder_cnn_channels = tuple(
        int(value) for value in kwargs.pop("encoder_cnn_channels", (8, 16))
    )
    encoder_cnn_kernel_size = int(kwargs.pop("encoder_cnn_kernel_size", 5))
    encoder_cnn_pooled_subcarriers = int(
        kwargs.pop("encoder_cnn_pooled_subcarriers", 8)
    )

    def dataset_loader(path: str | Path, seed: int) -> ExperimentDatasetBundle:
        return load_gjwifi_experiment_dataset(
            path,
            seed,
            normalization_path,
            processed_root,
            normalization_mode=normalization_mode,
            packet_loss_rate=packet_loss_rate,
            packet_loss_seed=packet_loss_seed,
            packet_loss_model=packet_loss_model,
            packet_loss_burst_length=packet_loss_burst_length,
            packet_loss_resample_each_epoch=packet_loss_resample_each_epoch,
            packet_loss_rate_choices=packet_loss_rate_choices,
        )

    def model_factory(**settings: Any) -> nn.Module:
        return build_ehunam_model(
            encoder_name=encoder_name, encoder_output_size=encoder_output_size,
            encoder_hidden_size=encoder_hidden_size, encoder_dropout=encoder_dropout,
            encoder_activation=encoder_activation, encoder_num_layers=encoder_num_layers,
            encoder_cnn_channels=encoder_cnn_channels,
            encoder_cnn_kernel_size=encoder_cnn_kernel_size,
            encoder_cnn_pooled_subcarriers=encoder_cnn_pooled_subcarriers,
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
    parser.add_argument("--no-test", dest="evaluate_test", action="store_false", default=None)
    args = parser.parse_args()
    _run_config(
        settings_path=args.settings, run_multiple_seeds=run_multiple_seeds,
        dataset_path=args.dataset, results_dir=args.results_dir,
        epochs_override=args.epochs, evaluate_test=args.evaluate_test,
    )


if __name__ == "__main__":
    main()
