"""Diagnose transient CfC loss spikes with minibatch-level measurements."""

from pathlib import Path
import csv
import json
import os

import matplotlib

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib").resolve()))
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.experiments.splitting import make_split_indices
from src.data.toy.dataset import ToyHARDataset
from src.models import CfCClassifier
from src.training import evaluate


DATASET_PATH = Path(
    "data/processed/toy/toy_dataset_strong_irregular_3s_variable_noise0p3.npz"
)
RESULTS_DIR = Path("results/toy/diagnostics/cfc_spikes/strong_irregular_seed1")
FIGURE_PATH = Path(
    "figures/toy/diagnostics/cfc_spikes/"
    "cfc_strong_irregular_seed1_gradient_diagnostics.pdf"
)
SEED = 1
EPOCHS = 80
BATCH_SIZE = 32
LEARNING_RATE = 7e-4


def tensor_norm(tensors: list[torch.Tensor]) -> float:
    squared_norm = sum(
        float(torch.sum(tensor.detach() ** 2).item())
        for tensor in tensors
    )
    return squared_norm**0.5


def make_run_components() -> tuple[
    CfCClassifier,
    DataLoader,
    DataLoader,
    nn.Module,
]:
    """Recreate the original seed-1 model, split, and shuffled loader."""
    torch.manual_seed(SEED)
    full_dataset = ToyHARDataset(DATASET_PATH)
    train_idx, val_idx, _ = make_split_indices(len(full_dataset), seed=SEED)
    train_loader = DataLoader(
        ToyHARDataset(DATASET_PATH, train_idx),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        ToyHARDataset(DATASET_PATH, val_idx),
        batch_size=BATCH_SIZE,
    )
    model = CfCClassifier(
        hidden_size=27,
        num_layers=2,
        activation="relu",
        backbone_units=64,
        backbone_layers=1,
    )
    return model, train_loader, val_loader, nn.CrossEntropyLoss()


def run_variant(name: str, clip_norm: float | None) -> tuple[Path, Path]:
    model, train_loader, val_loader, loss_fn = make_run_components()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    batch_rows: list[dict[str, float | int | str]] = []
    epoch_rows: list[dict[str, float | int | str]] = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_samples = 0
        epoch_batch_rows = []

        for batch_index, batch in enumerate(train_loader, start=1):
            signals = batch["signals"]
            delta_times = batch["delta_times"]
            lengths = batch["length"]
            labels = batch["label"]

            optimizer.zero_grad()
            logits = model(signals, delta_times, lengths)
            loss = loss_fn(logits, labels)
            loss.backward()

            named_parameters = [
                (parameter_name, parameter)
                for parameter_name, parameter in model.named_parameters()
                if parameter.requires_grad
            ]
            parameters = [parameter for _, parameter in named_parameters]
            gradients = [
                parameter.grad
                for parameter in parameters
                if parameter.grad is not None
            ]
            gradient_norm = tensor_norm(gradients)
            parameter_gradient_norms = [
                (
                    parameter_name,
                    float(torch.linalg.vector_norm(parameter.grad).item()),
                )
                for parameter_name, parameter in named_parameters
                if parameter.grad is not None
            ]
            max_gradient_parameter, max_gradient_parameter_norm = max(
                parameter_gradient_norms,
                key=lambda item: item[1],
            )
            parameter_norm = tensor_norm(parameters)
            before_step = [parameter.detach().clone() for parameter in parameters]

            if clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(parameters, max_norm=clip_norm)
            clipped_gradient_norm = tensor_norm(
                [
                    parameter.grad
                    for parameter in parameters
                    if parameter.grad is not None
                ]
            )
            optimizer.step()
            update_norm = tensor_norm(
                [
                    parameter.detach() - previous
                    for parameter, previous in zip(parameters, before_step)
                ]
            )

            valid_steps = (
                torch.arange(delta_times.shape[1]).unsqueeze(0)
                < lengths.unsqueeze(1)
            )
            valid_delta_times = delta_times[valid_steps]
            row: dict[str, float | int | str] = {
                "variant": name,
                "epoch": epoch,
                "batch": batch_index,
                "batch_loss": float(loss.item()),
                "gradient_norm": gradient_norm,
                "max_gradient_parameter": max_gradient_parameter,
                "max_gradient_parameter_norm": max_gradient_parameter_norm,
                "clipped_gradient_norm": clipped_gradient_norm,
                "parameter_norm": parameter_norm,
                "update_norm": update_norm,
                "delta_t_mean": float(valid_delta_times.mean().item()),
                "delta_t_max": float(valid_delta_times.max().item()),
                "length_min": int(lengths.min().item()),
                "length_max": int(lengths.max().item()),
            }
            for class_id in range(logits.shape[1]):
                row[f"class_{class_id}_count"] = int(
                    torch.sum(labels == class_id).item()
                )
            batch_rows.append(row)
            epoch_batch_rows.append(row)

            batch_size = int(labels.shape[0])
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

        val_metrics = evaluate(
            model,
            val_loader,
            loss_fn,
            torch.device("cpu"),
        )
        epoch_rows.append(
            {
                "variant": name,
                "epoch": epoch,
                "train_loss": total_loss / total_samples,
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "gradient_norm_max": max(
                    float(row["gradient_norm"]) for row in epoch_batch_rows
                ),
                "gradient_norm_median": float(
                    np.median(
                        [
                            float(row["gradient_norm"])
                            for row in epoch_batch_rows
                        ]
                    )
                ),
                "update_norm_max": max(
                    float(row["update_norm"]) for row in epoch_batch_rows
                ),
            }
        )
        print(
            f"{name:10s} | epoch {epoch:03d} | "
            f"train loss {epoch_rows[-1]['train_loss']:.4f} | "
            f"val loss {epoch_rows[-1]['val_loss']:.4f} | "
            f"max grad {epoch_rows[-1]['gradient_norm_max']:.3f}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    batch_path = RESULTS_DIR / f"{name}_batch_diagnostics.csv"
    epoch_path = RESULTS_DIR / f"{name}_epoch_diagnostics.csv"
    for path, rows in ((batch_path, batch_rows), (epoch_path, epoch_rows)):
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return batch_path, epoch_path


def read_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return {
        key: np.asarray([float(row[key]) for row in rows])
        for key in rows[0]
        if key != "variant"
    }


def plot_diagnostics(epoch_paths: dict[str, Path]) -> None:
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(14, 8),
        constrained_layout=True,
    )
    for row, (name, path) in enumerate(epoch_paths.items()):
        values = read_csv(path)
        display_name = {
            "ohne_clipping": "Ohne Clipping",
            "clipping_1": "Clipping (Norm 1,0)",
        }.get(name, name)
        axes[row, 0].plot(values["epoch"], values["train_loss"], label="Training")
        axes[row, 0].plot(values["epoch"], values["val_loss"], label="Validation")
        axes[row, 0].set_ylabel(f"{display_name}\nLoss")
        axes[row, 0].set_title("Loss")
        axes[row, 0].legend()

        axes[row, 1].plot(values["epoch"], values["gradient_norm_max"])
        if name == "clipping_1":
            axes[row, 1].axhline(
                1.0,
                color="tab:red",
                linestyle="--",
                label="Clipping-Grenze",
            )
            axes[row, 1].legend()
        axes[row, 1].set_yscale("log")
        axes[row, 1].set_title("Max. Gradientennorm vor Clipping")

        axes[row, 2].plot(values["epoch"], values["update_norm_max"])
        axes[row, 2].set_yscale("log")
        axes[row, 2].set_title("Max. Parameterupdate")

        for axis in axes[row]:
            axis.set_xlabel("Epoche")
            axis.grid(alpha=0.25)

    fig.suptitle("CfC-Diagnose bei stark irregulärer Abtastung (Seed 1)")
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH)
    plt.close(fig)


def main() -> None:
    outputs = {}
    for name, clip_norm in (("ohne_clipping", None), ("clipping_1", 1.0)):
        batch_path, epoch_path = run_variant(name, clip_norm)
        outputs[name] = {
            "batch_diagnostics": str(batch_path),
            "epoch_diagnostics": str(epoch_path),
            "clip_norm": clip_norm,
        }
    plot_diagnostics(
        {
            name: Path(paths["epoch_diagnostics"])
            for name, paths in outputs.items()
        }
    )
    summary_path = RESULTS_DIR / "diagnostic_setup.json"
    summary_path.write_text(
        json.dumps(
            {
                "dataset_path": str(DATASET_PATH),
                "seed": SEED,
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "model": {
                    "hidden_size": 27,
                    "num_layers": 2,
                    "backbone_units": 64,
                    "backbone_layers": 1,
                },
                "variants": outputs,
                "figure_path": str(FIGURE_PATH),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved diagnostic figure to: {FIGURE_PATH}")


if __name__ == "__main__":
    main()
