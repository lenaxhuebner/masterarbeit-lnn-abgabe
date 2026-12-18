import csv
from pathlib import Path

import numpy as np
import torch
from scipy.io import savemat

from src.data.ehunam.dataset import (
    EHUNAMWindowDataset,
    collate_ehunam_windows,
)
from src.data.ehunam.preprocessing import prepare_recording
from src.experiments.ehunam.run import (
    build_ehunam_model,
    load_ehunam_experiment_dataset,
)
from src.models import (
    CausalResidualTemporalConv,
    CSICNNEncoder,
    CSIDualMLPEncoder,
    CSIMLPEncoder,
    EncoderTemporalClassifier,
)


FIELDS = [
    "window_id",
    "relative_path",
    "recording_group_id",
    "receiver",
    "subject",
    "activity",
    "split",
    "valid_frame_start",
    "valid_frame_stop",
    "frame_count",
    "observed_duration_seconds",
]


def _write_recording(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame_values = np.arange(1, 7, dtype=np.float64).reshape(-1, 1)
    csi = np.repeat(frame_values, 256, axis=1).astype(np.complex128) * (1 + 1j)
    savemat(
        path,
        {
            "CSI": csi,
            "TimeStamp": [[0.0], [0.2], [-1.0], [0.6], [1.0], [1.4]],
            "RSSI": np.full((6, 1), -50),
            "BW": 80,
            "Subcarriers": 256,
        },
    )


def _row(
    path: str,
    group: str,
    subject: str,
    split: str,
    start: int,
    stop: int,
    activity: str = "W",
) -> dict[str, str | int | float]:
    return {
        "window_id": f"{group}|rx=1|window={start}",
        "relative_path": path,
        "recording_group_id": group,
        "receiver": "1",
        "subject": subject,
        "activity": activity,
        "split": split,
        "valid_frame_start": start,
        "valid_frame_stop": stop,
        "frame_count": stop - start,
        "observed_duration_seconds": 0.8,
    }


def _build_fixture(tmp_path: Path) -> tuple[Path, Path]:
    data_root = tmp_path / "raw"
    specifications = [
        ("irregular/MC1_05_1_HAR_a_W_#_#_01.mat", "group-a", "a", "train"),
        ("irregular/MC1_05_1_HAR_f_S_#_#_01.mat", "group-f", "f", "validation"),
        ("irregular/MC1_05_1_HAR_d_J_#_#_01.mat", "group-d", "d", "test"),
    ]
    rows = []
    for relative_path, group, subject, split in specifications:
        _write_recording(data_root / relative_path)
        activity = {"train": "W", "validation": "S", "test": "J"}[split]
        rows.append(
            _row(relative_path, group, subject, split, 0, 3, activity)
        )
    # Ein zweites, kuerzeres Trainingsfenster prueft das Padding.
    rows.append(
        _row(specifications[0][0], "group-a", "a", "train", 3, 5, "W")
    )
    manifest = tmp_path / "windows.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return manifest, data_root


def test_dataset_returns_active_carriers_and_original_time_gaps(tmp_path: Path) -> None:
    manifest, data_root = _build_fixture(tmp_path)
    dataset = EHUNAMWindowDataset(manifest, data_root)

    sample = dataset[0]

    assert sample["signals"].shape == (3, 241)
    assert sample["signals"].dtype == torch.float32
    torch.testing.assert_close(sample["times"], torch.tensor([0.0, 0.2, 0.6]))
    torch.testing.assert_close(
        sample["delta_times"], torch.tensor([0.0, 0.2, 0.4])
    )
    assert sample["length"].item() == 3
    assert sample["label"].item() == 0


def test_dataset_applies_explicit_per_subcarrier_normalization(tmp_path: Path) -> None:
    manifest, data_root = _build_fixture(tmp_path)
    normalization_path = tmp_path / "normalization.npz"
    np.savez(
        normalization_path,
        mean=np.full(241, 1.0, dtype=np.float32),
        standard_deviation=np.full(241, 2.0, dtype=np.float32),
    )
    dataset = EHUNAMWindowDataset(
        manifest,
        data_root,
        normalization_path=normalization_path,
    )

    sample = dataset[0]

    # Der erste komplexe CSI-Wert hat die Amplitude sqrt(2). Fuer jeden
    # Subtraeger wird damit dieselbe Transformation (x - 1) / 2 erwartet.
    expected = torch.tensor((np.sqrt(2.0) - 1.0) / 2.0, dtype=torch.float32)
    torch.testing.assert_close(sample["signals"][0], expected.expand(241))


def test_dataset_can_return_lrt_phase_and_combined_features(tmp_path: Path) -> None:
    manifest, data_root = _build_fixture(tmp_path)

    phase_dataset = EHUNAMWindowDataset(
        manifest,
        data_root,
        use_normalization=False,
        feature_representation="phase_lrt",
    )
    combined_dataset = EHUNAMWindowDataset(
        manifest,
        data_root,
        use_normalization=False,
        feature_representation="amplitude_phase_lrt",
    )

    phase_sample = phase_dataset[0]
    combined_sample = combined_dataset[0]
    assert phase_dataset.input_size == 241
    assert combined_dataset.input_size == 482
    assert phase_sample["signals"].shape == (3, 241)
    assert combined_sample["signals"].shape == (3, 482)
    torch.testing.assert_close(
        combined_sample["signals"][:, 241:], phase_sample["signals"]
    )


def test_collate_pads_only_to_longest_window(tmp_path: Path) -> None:
    manifest, data_root = _build_fixture(tmp_path)
    dataset = EHUNAMWindowDataset(manifest, data_root)

    batch = collate_ehunam_windows([dataset[0], dataset[3]])

    assert batch["signals"].shape == (2, 3, 241)
    assert batch["delta_times"].shape == (2, 3)
    torch.testing.assert_close(batch["length"], torch.tensor([3, 2]))
    # Rechts wird wie beim Toy-Datensatz der letzte gueltige Wert wiederholt;
    # fuer den wiederholten Zeitpunkt ist der Zeitabstand gleich null.
    torch.testing.assert_close(batch["signals"][1, 2], batch["signals"][1, 1])
    torch.testing.assert_close(batch["times"][1, 2], batch["times"][1, 1])
    assert batch["delta_times"][1, 2].item() == 0.0
    assert batch["window_id"] == [dataset.rows[0]["window_id"], dataset.rows[3]["window_id"]]


def test_experiment_adapter_preserves_stored_subject_splits(tmp_path: Path) -> None:
    manifest, data_root = _build_fixture(tmp_path)

    bundle = load_ehunam_experiment_dataset(manifest, seed=123, data_root=data_root)

    assert np.array_equal(bundle.train_indices, [0, 3])
    assert np.array_equal(bundle.validation_indices, [1])
    assert np.array_equal(bundle.test_indices, [2])
    assert bundle.input_size == 241
    assert bundle.num_classes == 6
    assert bundle.collate_fn is collate_ehunam_windows
    assert bundle.metadata["temporal_aggregation"] is False
    assert bundle.metadata["normalization_path"] is None
    assert (
        bundle.metadata["normalization"]
        == "train_split_per_subcarrier_standardization"
    )


def test_ehunam_factory_builds_cnn_encoder_and_temporal_model() -> None:
    model = build_ehunam_model(
        model_name="lstm",
        input_size=241,
        num_classes=6,
        hidden_size=8,
        num_layers=1,
        activation="tanh",
        wiring_sparsity_level=0.2,
        ode_unfolds=6,
        cnn_channels=8,
        cnn_kernel_size=3,
        cfc_backbone_units=16,
        cfc_backbone_layers=1,
        encoder_name="cnn",
        encoder_output_size=12,
    )

    assert isinstance(model, EncoderTemporalClassifier)
    assert isinstance(model.encoder, CSICNNEncoder)
    assert model.encoder.output_size == 12
    assert model.temporal_model.lstm.input_size == 12
    assert model.experiment_metadata["encoder_name"] == "cnn"


def test_ehunam_factory_can_select_mlp_encoder() -> None:
    model = build_ehunam_model(
        model_name="lstm",
        input_size=241,
        num_classes=6,
        hidden_size=8,
        num_layers=1,
        activation="tanh",
        wiring_sparsity_level=0.2,
        ode_unfolds=6,
        cnn_channels=8,
        cnn_kernel_size=3,
        cfc_backbone_units=16,
        cfc_backbone_layers=1,
        encoder_name="mlp",
        encoder_output_size=12,
        encoder_hidden_size=20,
    )

    assert isinstance(model.encoder, CSIMLPEncoder)
    assert model.temporal_model.lstm.input_size == 12
    assert model.experiment_metadata["encoder_hidden_size"] == 20


def test_ehunam_factory_can_add_causal_temporal_convolution() -> None:
    model = build_ehunam_model(
        model_name="lstm",
        input_size=241,
        num_classes=6,
        hidden_size=8,
        num_layers=1,
        activation="lstm_internal",
        wiring_sparsity_level=0.2,
        ode_unfolds=6,
        cnn_channels=8,
        cnn_kernel_size=3,
        cfc_backbone_units=16,
        cfc_backbone_layers=1,
        encoder_name="mlp",
        encoder_output_size=12,
        temporal_conv_enabled=True,
        temporal_conv_kernel_size=5,
        temporal_conv_dropout=0.1,
    )

    assert isinstance(
        model.temporal_feature_encoder,
        CausalResidualTemporalConv,
    )
    assert model.temporal_feature_encoder.kernel_size == 5
    assert model.experiment_metadata["temporal_conv_enabled"] is True
    assert model.experiment_metadata["temporal_conv_causal"] is True


def test_ehunam_factory_can_select_dual_mlp_encoder() -> None:
    model = build_ehunam_model(
        model_name="lstm",
        input_size=482,
        num_classes=6,
        hidden_size=8,
        num_layers=1,
        activation="tanh",
        wiring_sparsity_level=0.2,
        ode_unfolds=6,
        cnn_channels=8,
        cnn_kernel_size=3,
        cfc_backbone_units=16,
        cfc_backbone_layers=1,
        encoder_name="dual_mlp",
        encoder_output_size=12,
        encoder_hidden_size=20,
    )

    assert isinstance(model.encoder, CSIDualMLPEncoder)
    assert model.encoder.amplitude_encoder.input_size == 241
    assert model.encoder.phase_encoder.input_size == 241
    assert model.temporal_model.lstm.input_size == 12
    assert model.experiment_metadata["encoder_fusion"] == "concatenate"


def test_dataset_can_read_processed_recording_without_mat_file(tmp_path: Path) -> None:
    manifest, data_root = _build_fixture(tmp_path)
    relative_path = Path("irregular/MC1_05_1_HAR_a_W_#_#_01.mat")
    raw_path = data_root / relative_path
    processed_root = tmp_path / "processed"
    prepare_recording(raw_path, relative_path, processed_root)
    raw_path.unlink()

    dataset = EHUNAMWindowDataset(
        manifest,
        data_root,
        processed_root=processed_root,
        require_processed=False,
    )
    sample = dataset[0]

    assert sample["signals"].shape == (3, 241)
    torch.testing.assert_close(sample["delta_times"], torch.tensor([0.0, 0.2, 0.4]))
