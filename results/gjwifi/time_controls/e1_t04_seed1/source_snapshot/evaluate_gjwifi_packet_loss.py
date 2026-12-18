"""Evaluate fixed GJWiFi LOSO checkpoints under synthetic test-time packet loss."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.data.gjwifi.dataset import GJWiFiDataset, collate_gjwifi_samples
from src.experiments.ehunam.run import build_ehunam_model
from src.training.evaluate import evaluate
from src.training.samplers import LengthBucketBatchSampler


DEFAULT_RUN_ROOT = Path("results/gjwifi/runs/final_model_comparison/e1")
DEFAULT_OUTPUT_DIR = Path("results/gjwifi/packet_loss/e1_t04_seed1")
MODEL_DIRS = {"lstm": "mlp_lstm_t04", "cfc": "mlp_cfc_t04"}
METRICS = (
    "loss",
    "accuracy",
    "f1_macro",
    "precision_weighted",
    "recall_weighted",
    "f1_weighted",
)


def _single_summary(
    variant_root: Path, model_name: str, subject: int
) -> tuple[Path, dict]:
    directory = variant_root / f"subject_{subject:02d}"
    matches = sorted(directory.glob(f"{model_name}_seed1_*_summary.json"))
    if len(matches) != 1:
        raise ValueError(f"Expected one seed-1 summary in {directory}, found {len(matches)}")
    path = matches[0]
    return path, json.loads(path.read_text(encoding="utf-8"))


def _build_model(summary: dict, device: torch.device) -> nn.Module:
    metadata = summary["model_metadata"]
    model = build_ehunam_model(
        encoder_name=metadata["encoder_name"],
        encoder_output_size=int(metadata["encoder_output_size"]),
        encoder_hidden_size=int(metadata["encoder_hidden_size"]),
        encoder_dropout=float(metadata["encoder_dropout"]),
        encoder_activation=metadata["encoder_activation"],
        encoder_num_layers=int(metadata["encoder_num_layers"]),
        model_name=summary["model_name"],
        input_size=int(summary["input_size"]),
        num_classes=int(summary["num_classes"]),
        hidden_size=int(summary["hidden_size"]),
        num_layers=int(summary["num_layers"]),
        activation=summary["activation"],
        wiring_sparsity_level=0.2,
        ode_unfolds=6,
        cnn_channels=32,
        cnn_kernel_size=3,
        cfc_backbone_units=int(summary.get("cfc_backbone_units") or 128),
        cfc_backbone_layers=int(summary.get("cfc_backbone_layers") or 1),
        temporal_dropout=float(summary.get("temporal_dropout") or 0.0),
        lstm_aggregation=summary["lstm_aggregation"],
        lstm_classifier_hidden_size=summary.get("lstm_classifier_hidden_size"),
        lstm_classifier_dropout=float(summary.get("lstm_classifier_dropout") or 0.0),
        lstm_bidirectional=bool(summary.get("lstm_bidirectional") or False),
    )
    state = torch.load(summary["checkpoint_path"], map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


def _test_loader(
    summary: dict,
    *,
    rate: float,
    loss_seed: int,
    loss_model: str,
    time_mode: str,
) -> tuple[DataLoader, int, float]:
    dataset = GJWiFiDataset(
        summary["dataset_path"],
        processed_root="data/processed/gjwifi/paper_amplitude_hampel",
        normalization_mode=summary["dataset_metadata"]["normalization_mode"],
        packet_loss_rate={"test": rate},
        packet_loss_seed=loss_seed,
        packet_loss_model=loss_model,
        burst_length=8,
        packet_loss_time_mode=time_mode,
    )
    test_indices = np.flatnonzero(dataset.split_assignments == "test")
    subset = Subset(dataset, test_indices.tolist())
    lengths = dataset.sequence_lengths[test_indices]
    original_lengths = np.asarray(
        [int(dataset.rows[index]["frame_count"]) for index in test_indices],
        dtype=np.float64,
    )
    sampler = LengthBucketBatchSampler(
        lengths,
        batch_size=int(summary["batch_size"]),
        shuffle=False,
        seed=0,
    )
    loader = DataLoader(
        subset,
        batch_sampler=sampler,
        collate_fn=collate_gjwifi_samples,
        num_workers=0,
    )
    return loader, len(test_indices), float(np.mean(lengths / original_lengths))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _aggregate(raw_rows: list[dict[str, object]]) -> tuple[list[dict], list[dict]]:
    subject_rows: list[dict[str, object]] = []
    keys = sorted({
        (str(row["model"]), int(row["subject"]), str(row["loss_model"]), float(row["loss_rate"]))
        for row in raw_rows
    })
    for model, subject, loss_model, rate in keys:
        selected = [
            row for row in raw_rows
            if row["model"] == model
            and int(row["subject"]) == subject
            and row["loss_model"] == loss_model
            and float(row["loss_rate"]) == rate
        ]
        output: dict[str, object] = {
            "model": model,
            "subject": subject,
            "loss_model": loss_model,
            "loss_rate": rate,
            "loss_seed_count": len(selected),
            "remaining_packet_fraction_mean": float(np.mean([
                float(row["remaining_packet_fraction"]) for row in selected
            ])),
        }
        for metric in METRICS:
            values = np.asarray([float(row[metric]) for row in selected])
            output[f"{metric}_mean"] = float(values.mean())
            output[f"{metric}_std_over_loss_seeds"] = float(
                values.std(ddof=1) if len(values) > 1 else 0.0
            )
        subject_rows.append(output)

    clean = {
        (str(row["model"]), int(row["subject"])): float(row["f1_macro_mean"])
        for row in subject_rows if float(row["loss_rate"]) == 0.0
    }
    for row in subject_rows:
        row["f1_macro_change_from_clean"] = (
            float(row["f1_macro_mean"]) - clean[(str(row["model"]), int(row["subject"]))]
        )

    summary_rows: list[dict[str, object]] = []
    condition_keys = sorted({
        (str(row["model"]), str(row["loss_model"]), float(row["loss_rate"]))
        for row in subject_rows
    })
    for model, loss_model, rate in condition_keys:
        selected = [
            row for row in subject_rows
            if row["model"] == model
            and row["loss_model"] == loss_model
            and float(row["loss_rate"]) == rate
        ]
        output = {
            "model": model,
            "loss_model": loss_model,
            "loss_rate": rate,
            "subject_count": len(selected),
            "loss_seeds_per_subject": int(selected[0]["loss_seed_count"]),
            "remaining_packet_fraction_mean": float(np.mean([
                float(row["remaining_packet_fraction_mean"]) for row in selected
            ])),
        }
        for metric in METRICS:
            values = np.asarray([float(row[f"{metric}_mean"]) for row in selected])
            output[f"{metric}_mean"] = float(values.mean())
            output[f"{metric}_std_over_subjects"] = float(
                values.std(ddof=1) if len(values) > 1 else 0.0
            )
        changes = np.asarray([
            float(row["f1_macro_change_from_clean"]) for row in selected
        ])
        output["f1_macro_change_from_clean_mean"] = float(changes.mean())
        output["f1_macro_change_from_clean_std_over_subjects"] = float(
            changes.std(ddof=1) if len(changes) > 1 else 0.0
        )
        summary_rows.append(output)
    return subject_rows, summary_rows


def run(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    raw_rows: list[dict[str, object]] = []
    variants = (
        [
            (label, model_name, Path(root))
            for label, model_name, root in args.checkpoint_variant
        ]
        if args.checkpoint_variant
        else [
            (model_name, model_name, args.run_root / MODEL_DIRS[model_name])
            for model_name in args.models
        ]
    )
    for variant_label, model_name, variant_root in variants:
        for subject in args.subjects:
            summary_path, training_summary = _single_summary(
                variant_root, model_name, subject
            )
            model = _build_model(training_summary, device)
            cached_clean: tuple[dict[str, float], int, float] | None = None
            for loss_model in args.loss_models:
                for rate in args.rates:
                    seeds = [0] if rate == 0.0 else args.loss_seeds
                    for loss_seed in seeds:
                        if rate == 0.0 and cached_clean is not None:
                            metrics, test_size, remaining = cached_clean
                        else:
                            loader, test_size, remaining = _test_loader(
                                training_summary,
                                rate=rate,
                                loss_seed=loss_seed,
                                loss_model=loss_model,
                                time_mode=args.time_mode,
                            )
                            metrics = evaluate(
                                model, loader, nn.CrossEntropyLoss(), device
                            )
                            if rate == 0.0:
                                cached_clean = metrics, test_size, remaining
                                expected = float(training_summary["test_f1_macro"])
                                if not np.isclose(metrics["f1_macro"], expected, atol=1e-8):
                                    raise RuntimeError(
                                        f"Clean checkpoint mismatch for {variant_label} "
                                        f"subject {subject}: {metrics['f1_macro']} != {expected}"
                                    )
                        row: dict[str, object] = {
                            "model": variant_label,
                            "subject": subject,
                            "loss_model": loss_model,
                            "loss_rate": rate,
                            "loss_seed": loss_seed,
                            "burst_length": 8 if loss_model == "burst" else "",
                            "test_size": test_size,
                            "remaining_packet_fraction": remaining,
                            "training_summary": str(summary_path),
                            "checkpoint": training_summary["checkpoint_path"],
                        }
                        row.update(metrics)
                        raw_rows.append(row)
                        print(
                            f"{variant_label} S{subject:02d} {loss_model} "
                            f"loss={rate:.0%} seed={loss_seed} | "
                            f"macro-F1={metrics['f1_macro']:.4f}",
                            flush=True,
                        )
                        _write_csv(args.output_dir / "packet_loss_raw.csv", raw_rows)

    subject_rows, summary_rows = _aggregate(raw_rows)
    _write_csv(args.output_dir / "packet_loss_subjects.csv", subject_rows)
    _write_csv(args.output_dir / "packet_loss_summary.csv", summary_rows)
    payload = {
        "protocol": {
            "training_packet_loss": "varies_by_checkpoint_variant",
            "validation_packet_loss": 0.0,
            "test_only_packet_loss": True,
            "models": [label for label, _, _ in variants],
            "subjects": args.subjects,
            "rates": args.rates,
            "loss_models": args.loss_models,
            "loss_seeds": args.loss_seeds,
            "burst_length": 8,
            "packet_loss_time_mode": args.time_mode,
            "checkpoint_selection": "validation_loss",
        },
        "summary": summary_rows,
    }
    (args.output_dir / "packet_loss_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--models", nargs="+", choices=MODEL_DIRS, default=list(MODEL_DIRS))
    parser.add_argument(
        "--checkpoint-variant",
        nargs=3,
        action="append",
        default=[],
        metavar=("LABEL", "MODEL", "ROOT"),
        help=(
            "Evaluate a named checkpoint variant. ROOT contains subject_01, ...; "
            "MODEL is lstm or cfc. May be repeated."
        ),
    )
    parser.add_argument("--subjects", nargs="+", type=int, default=list(range(1, 11)))
    parser.add_argument(
        "--rates", nargs="+", type=float, default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    )
    parser.add_argument(
        "--loss-models", nargs="+", choices=("iid", "burst"), default=["iid", "burst"]
    )
    parser.add_argument("--loss-seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument(
        "--time-mode",
        choices=("preserve", "compressed"),
        default="preserve",
        help="Preserve packet-loss gaps or replace them by nominal intervals.",
    )
    args = parser.parse_args()
    if any(subject < 1 or subject > 10 for subject in args.subjects):
        parser.error("subjects must be between 1 and 10")
    if any(model not in MODEL_DIRS for _, model, _ in args.checkpoint_variant):
        parser.error("checkpoint-variant MODEL must be lstm or cfc")
    if any(rate < 0.0 or rate >= 1.0 for rate in args.rates):
        parser.error("rates must be in [0, 1)")
    if len(set(args.rates)) != len(args.rates):
        parser.error("rates must be unique")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
