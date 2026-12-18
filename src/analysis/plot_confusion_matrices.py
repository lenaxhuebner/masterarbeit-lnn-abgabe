from pathlib import Path
import argparse
import os
import textwrap

import matplotlib

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib").resolve()))
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from src.analysis.result_sets import RESULT_SETS, load_result_summaries
from src.experiments.splitting import make_split_indices
from src.data.toy.dataset import ToyHARDataset
from src.data.toy.trajectories import CLASS_PARAMETERS
from src.models import (
    AutoNCPCfCClassifier,
    CfCClassifier,
    CNNLSTMClassifier,
    GRUClassifier,
    LTCClassifier,
    LiquidTimeConstantClassifier,
    LSTMClassifier,
)


def make_model(run: dict) -> torch.nn.Module:
    model_name = run["model_name"]
    hidden_size = int(run["hidden_size"])
    num_layers = int(run.get("num_layers", 1))
    activation = str(run.get("activation", "tanh"))

    if model_name == "cfc":
        return CfCClassifier(
            hidden_size=hidden_size,
            num_layers=num_layers,
            activation=activation,
            backbone_units=int(run.get("cfc_backbone_units") or 128),
            backbone_layers=int(run.get("cfc_backbone_layers") or 1),
        )
    if model_name == "cfc_autoncp":
        sparsity = run.get("wiring_sparsity_level")
        return AutoNCPCfCClassifier(
            hidden_size=hidden_size,
            sparsity_level=0.2 if sparsity is None else float(sparsity),
        )
    if model_name == "lnn":
        return LiquidTimeConstantClassifier(
            hidden_size=hidden_size,
            num_layers=num_layers,
            activation=activation,
        )
    if model_name == "gru":
        return GRUClassifier(
            hidden_size=hidden_size,
            num_layers=num_layers,
            activation=activation,
        )
    if model_name == "lstm":
        return LSTMClassifier(
            hidden_size=hidden_size,
            num_layers=num_layers,
            activation=activation,
        )
    if model_name == "cnn_lstm":
        return CNNLSTMClassifier(
            cnn_channels=int(run.get("cnn_channels", 32)),
            kernel_size=int(run.get("cnn_kernel_size", 3)),
            hidden_size=hidden_size,
            num_layers=num_layers,
            activation=activation,
        )
    if model_name == "ltc":
        return LTCClassifier(
            hidden_size=hidden_size,
            num_layers=num_layers,
            ode_unfolds=int(run.get("ode_unfolds", 6)),
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def find_checkpoint(run: dict) -> Path:
    stored_path = Path(run["checkpoint_path"])
    if stored_path.exists():
        return stored_path

    matches = list(Path("results/toy").rglob(f"{run['run_id']}_best_model.pt"))
    if not matches:
        raise FileNotFoundError(f"No checkpoint found for {run['run_id']}")
    return matches[0]


def load_test_indices_and_class_names(
    dataset_path: str | Path,
    seed: int,
) -> tuple[np.ndarray, list[str]]:
    """Load a stored test split when available, otherwise recreate it."""
    dataset = ToyHARDataset(dataset_path)
    with np.load(dataset_path) as dataset_file:
        if "split_assignments" in dataset_file.files:
            assignments = dataset_file["split_assignments"].astype(str)
            test_indices = np.flatnonzero(assignments == "test")
        else:
            _, _, test_indices = make_split_indices(len(dataset), seed=seed)

        if "class_names" in dataset_file.files:
            class_names = [
                str(name).replace("_", " ")
                for name in dataset_file["class_names"]
            ]
        else:
            class_names = [
                CLASS_PARAMETERS[class_id]["name"]
                for class_id in sorted(CLASS_PARAMETERS)
            ]
    return test_indices, class_names


@torch.no_grad()
def collect_predictions(
    summary: dict,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    all_targets = []
    all_predictions = []
    shared_class_names: list[str] | None = None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for run in summary["runs"]:
        dataset_path = run["dataset_path"]
        test_indices, class_names = load_test_indices_and_class_names(
            dataset_path,
            seed=int(run["seed"]),
        )
        if shared_class_names is None:
            shared_class_names = class_names
        elif shared_class_names != class_names:
            raise ValueError("Class names differ between stored runs")
        test_loader = DataLoader(
            ToyHARDataset(dataset_path, test_indices),
            batch_size=int(run.get("batch_size", 32)),
        )

        model = make_model(run).to(device)
        state_dict = torch.load(find_checkpoint(run), map_location=device)
        model.load_state_dict(state_dict)
        model.eval()

        for batch in test_loader:
            logits = model(
                batch["signals"].to(device),
                batch["delta_times"].to(device),
                batch["length"].to(device),
            )
            all_targets.extend(batch["label"].numpy())
            all_predictions.extend(logits.argmax(dim=1).cpu().numpy())

    if shared_class_names is None:
        raise RuntimeError("Summary does not contain any runs")
    return np.asarray(all_targets), np.asarray(all_predictions), shared_class_names


def save_confusion_matrix(
    label: str,
    summary: dict,
    output_dir: Path,
    result_title: str,
) -> Path:
    targets, predictions, class_names = collect_predictions(summary)
    matrix = confusion_matrix(
        targets,
        predictions,
        labels=np.arange(len(class_names)),
        normalize="true",
    )

    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    image = ax.imshow(matrix, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(image, ax=ax, label="Anteil")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=35, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Vorhergesagte Klasse")
    ax.set_ylabel("Wahre Klasse")
    ax.set_title(
        textwrap.fill(f"{result_title}: {label}", width=68),
        fontsize=12,
    )

    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]
            ax.text(
                column_index,
                row_index,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 0.5 else "black",
                fontsize=8,
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = confusion_matrix_path(label, output_dir)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def confusion_matrix_path(label: str, output_dir: Path) -> Path:
    filename = label.lower().replace(" ", "_") + "_confusion_matrix.pdf"
    return output_dir / filename


def plot_confusion_matrices(
    result_set_name: str,
    overwrite: bool = False,
) -> Path:
    config = RESULT_SETS[result_set_name]
    labeled_summaries = load_result_summaries(result_set_name)
    if not labeled_summaries:
        raise RuntimeError(f"No summaries found for result set: {result_set_name}")

    for label, summary in labeled_summaries:
        output_path = confusion_matrix_path(label, config.confusion_dir)
        if not overwrite and output_path.exists():
            print(f"Skipping existing confusion matrix: {output_path}")
            continue
        save_confusion_matrix(
            label,
            summary,
            config.confusion_dir,
            config.confusion_title,
        )
    return config.confusion_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create normalized confusion matrices for stored runs."
    )
    parser.add_argument(
        "result_set",
        choices=RESULT_SETS,
        help="Select which stored experiment results should be evaluated.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate confusion matrices that already exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = plot_confusion_matrices(
        args.result_set,
        overwrite=args.overwrite,
    )
    print(f"Saved confusion matrices to: {output_dir}")


if __name__ == "__main__":
    main()
