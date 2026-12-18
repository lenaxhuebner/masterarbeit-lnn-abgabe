"""Select amplitude/phase logit fusion on validation and evaluate it once on test."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.experiments.ehunam.run import (
    build_ehunam_model,
    load_ehunam_experiment_dataset,
)
from src.training import macro_f1_score


def _build_model(checkpoint: Path, device: torch.device) -> nn.Module:
    model = build_ehunam_model(
        model_name="lstm",
        input_size=241,
        num_classes=6,
        hidden_size=39,
        num_layers=2,
        activation="lstm_internal",
        wiring_sparsity_level=0.2,
        ode_unfolds=6,
        cnn_channels=32,
        cnn_kernel_size=3,
        cfc_backbone_units=128,
        cfc_backbone_layers=1,
        temporal_dropout=0.0,
        encoder_name="mlp",
        encoder_output_size=32,
        encoder_hidden_size=32,
        encoder_dropout=0.0,
        encoder_activation="gelu",
        encoder_num_layers=2,
    )
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.to(device).eval()


@torch.no_grad()
def _paired_logits(
    amplitude_model: nn.Module,
    phase_model: nn.Module,
    amplitude_loader: DataLoader,
    phase_loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    amplitude_logits = []
    phase_logits = []
    labels = []
    for amplitude_batch, phase_batch in zip(amplitude_loader, phase_loader, strict=True):
        torch.testing.assert_close(amplitude_batch["label"], phase_batch["label"])
        torch.testing.assert_close(amplitude_batch["length"], phase_batch["length"])
        amplitude_logits.append(
            amplitude_model(
                amplitude_batch["signals"].to(device),
                amplitude_batch["delta_times"].to(device),
                amplitude_batch["length"].to(device),
            ).cpu()
        )
        phase_logits.append(
            phase_model(
                phase_batch["signals"].to(device),
                phase_batch["delta_times"].to(device),
                phase_batch["length"].to(device),
            ).cpu()
        )
        labels.append(amplitude_batch["label"].cpu())
    return (
        torch.cat(amplitude_logits),
        torch.cat(phase_logits),
        torch.cat(labels),
    )


def _metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    predictions = logits.argmax(dim=1)
    return {
        "loss": float(nn.functional.cross_entropy(logits, labels).item()),
        "accuracy": float((predictions == labels).float().mean().item()),
        "f1_macro": macro_f1_score(labels, predictions, num_classes=logits.shape[1]),
    }


def _loader(bundle, indices: torch.Tensor | list[int]) -> DataLoader:
    return DataLoader(
        Subset(bundle.dataset, [int(index) for index in indices]),
        batch_size=8,
        shuffle=False,
        collate_fn=bundle.collate_fn,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--amplitude-checkpoint", type=Path, required=True)
    parser.add_argument("--phase-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amplitude_bundle = load_ehunam_experiment_dataset(
        args.manifest, seed=1, feature_representation="amplitude"
    )
    phase_bundle = load_ehunam_experiment_dataset(
        args.manifest, seed=1, feature_representation="phase_lrt"
    )
    amplitude_model = _build_model(args.amplitude_checkpoint, device)
    phase_model = _build_model(args.phase_checkpoint, device)

    val_amplitude, val_phase, val_labels = _paired_logits(
        amplitude_model,
        phase_model,
        _loader(amplitude_bundle, amplitude_bundle.validation_indices),
        _loader(phase_bundle, phase_bundle.validation_indices),
        device,
    )
    candidates = []
    for step in range(21):
        amplitude_weight = step / 20
        logits = amplitude_weight * val_amplitude + (1.0 - amplitude_weight) * val_phase
        candidates.append(
            {
                "amplitude_weight": amplitude_weight,
                **_metrics(logits, val_labels),
            }
        )
    best = max(
        candidates,
        key=lambda item: (item["f1_macro"], -item["loss"], item["accuracy"]),
    )

    test_amplitude, test_phase, test_labels = _paired_logits(
        amplitude_model,
        phase_model,
        _loader(amplitude_bundle, amplitude_bundle.test_indices),
        _loader(phase_bundle, phase_bundle.test_indices),
        device,
    )
    weight = float(best["amplitude_weight"])
    test_fused = weight * test_amplitude + (1.0 - weight) * test_phase
    result = {
        "selection_split": "validation",
        "selection_metric": "f1_macro",
        "selected_amplitude_weight": weight,
        "selected_phase_weight": 1.0 - weight,
        "validation_candidates": candidates,
        "test": {
            "amplitude": _metrics(test_amplitude, test_labels),
            "phase": _metrics(test_phase, test_labels),
            "fused": _metrics(test_fused, test_labels),
        },
        "device": str(device),
        "amplitude_checkpoint": str(args.amplitude_checkpoint),
        "phase_checkpoint": str(args.phase_checkpoint),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["test"], indent=2))
    print(f"Selected amplitude weight: {weight:.2f}")
    print(f"Saved result to: {args.output}")


if __name__ == "__main__":
    main()
