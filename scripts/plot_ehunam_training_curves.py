"""Plot comparable EHUNAM training histories for the final model variants.

The figure uses LOSO fold A and seed 1 for every model.  Every point is read
directly from the stored per-epoch history; no smoothing or interpolation is
applied.  Checkpoint markers denote the epoch with minimum validation loss.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ehunam-training-curves-mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "figures/ehunam/training_behavior"
OUTPUT_PATH = OUTPUT_DIR / "ehunam_training_curves.pdf"

RUNS = {
    "LSTM": {
        "color": "#4664AA",
        "history": ROOT / (
            "results/ehunam/runs/weekend_lstm_aggregation_search/"
            "final_loso_seeds123/fold_test_a/"
            "lstm_seed1_20260926_102531_history.csv"
        ),
        "summary": ROOT / (
            "results/ehunam/runs/weekend_lstm_aggregation_search/"
            "final_loso_seeds123/fold_test_a/"
            "lstm_seed1_20260926_102531_summary.json"
        ),
    },
    "CfC": {
        "color": "#009682",
        "history": ROOT / (
            "results/ehunam/runs/final_mlp_cfc_fixed_lr_loso_seeds123/"
            "fold_test_a/cfc_seed1_20261001_084701_history.csv"
        ),
        "summary": ROOT / (
            "results/ehunam/runs/final_mlp_cfc_fixed_lr_loso_seeds123/"
            "fold_test_a/cfc_seed1_20261001_084701_summary.json"
        ),
    },
    "CfC-AutoNCP": {
        "color": "#8CB63C",
        "history": ROOT / (
            "results/ehunam/runs/"
            "final_mlp_cfc_autoncp_fixed_lr_loso_seed_major/"
            "seed_1/fold_test_a/"
            "cfc_autoncp_seed1_20261023_170249_history.csv"
        ),
        "summary": ROOT / (
            "results/ehunam/runs/"
            "final_mlp_cfc_autoncp_fixed_lr_loso_seed_major/"
            "seed_1/fold_test_a/"
            "cfc_autoncp_seed1_20261023_170249_summary.json"
        ),
    },
    "LTC": {
        "color": "#A3107C",
        "history": ROOT / (
            "results/ehunam/runs/final_mlp_ltc_fixed_lr_loso_seed_major/"
            "seed_1/fold_test_a/ltc_seed1_20261101_092353_history.csv"
        ),
        "summary": ROOT / (
            "results/ehunam/runs/final_mlp_ltc_fixed_lr_loso_seed_major/"
            "seed_1/fold_test_a/ltc_seed1_20261101_092353_summary.json"
        ),
    },
}

# Convert TeX points to PostScript points so the apparent font size matches
# 12 pt in the surrounding pdfLaTeX document.
FONT_SIZE = 12 * 72 / 72.27
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "font.size": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE,
        "legend.fontsize": FONT_SIZE,
        "mathtext.fontset": "stix",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)


def read_history(path: Path) -> dict[str, np.ndarray]:
    """Read only the recorded epoch metrics required for the figure."""
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Empty history: {path}")

    columns = (
        "epoch",
        "train_loss",
        "val_loss",
        "train_f1_macro",
        "val_f1_macro",
    )
    missing = [name for name in columns if name not in rows[0]]
    if missing:
        raise ValueError(f"Missing columns {missing} in {path}")
    return {
        name: np.asarray([float(row[name]) for row in rows], dtype=float)
        for name in columns
    }


def validate_checkpoint(
    history: dict[str, np.ndarray], summary_path: Path
) -> tuple[int, dict]:
    """Ensure the plotted minimum agrees with the stored run summary."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    minimum_index = int(np.argmin(history["val_loss"]))
    checkpoint_epoch = int(history["epoch"][minimum_index])
    if checkpoint_epoch != int(summary["best_epoch"]):
        raise ValueError(
            f"Checkpoint mismatch for {summary_path}: history minimum is "
            f"epoch {checkpoint_epoch}, summary reports {summary['best_epoch']}"
        )
    if not np.isclose(
        history["val_loss"][minimum_index], float(summary["best_val_loss"])
    ):
        raise ValueError(f"Validation-loss mismatch for {summary_path}")
    return minimum_index, summary


def build_figure() -> tuple[plt.Figure, list[dict]]:
    """Build the two-panel, 15 cm wide thesis figure."""
    figure, (loss_ax, f1_ax) = plt.subplots(
        1, 2, figsize=(15 / 2.54, 7.7 / 2.54)
    )
    documentation: list[dict] = []

    for model_name, run in RUNS.items():
        history = read_history(run["history"])
        checkpoint_index, summary = validate_checkpoint(history, run["summary"])
        epochs = history["epoch"]
        color = run["color"]

        loss_ax.plot(
            epochs,
            history["train_loss"],
            color=color,
            linestyle="-",
            linewidth=1.2,
        )
        loss_ax.plot(
            epochs,
            history["val_loss"],
            color=color,
            linestyle="--",
            linewidth=1.2,
        )
        loss_ax.plot(
            epochs[checkpoint_index],
            history["val_loss"][checkpoint_index],
            marker="o",
            markersize=5,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=1.2,
            linestyle="none",
            zorder=5,
        )

        f1_ax.plot(
            epochs,
            100 * history["train_f1_macro"],
            color=color,
            linestyle="-",
            linewidth=1.2,
        )
        f1_ax.plot(
            epochs,
            100 * history["val_f1_macro"],
            color=color,
            linestyle="--",
            linewidth=1.2,
        )
        # This marker deliberately uses the validation-loss checkpoint rather
        # than the epoch with maximum validation Macro-F1.
        f1_ax.plot(
            epochs[checkpoint_index],
            100 * history["val_f1_macro"][checkpoint_index],
            marker="o",
            markersize=5,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=1.2,
            linestyle="none",
            zorder=5,
        )

        documentation.append(
            {
                "model": model_name,
                "run_id": summary["run_id"],
                "loso_test_subject": summary["dataset_metadata"][
                    "outer_test_subject"
                ],
                "seed": int(summary["seed"]),
                "epochs_recorded": len(epochs),
                "checkpoint_epoch": int(summary["best_epoch"]),
                "checkpoint_selection": "minimum validation loss",
                "history": str(run["history"].relative_to(ROOT)),
                "summary": str(run["summary"].relative_to(ROOT)),
            }
        )

    for axis in (loss_ax, f1_ax):
        axis.set_xlabel("Epoche")
        axis.set_xlim(1, 34)
        axis.set_xticks([1, 5, 10, 15, 20, 25, 30])
        axis.grid(alpha=0.18, linewidth=0.6)

    loss_ax.set_ylabel("Kreuzentropieverlust")
    loss_ax.set_ylim(0.35, 2.5)
    loss_ax.set_yticks([0.5, 1.0, 1.5, 2.0, 2.5])
    f1_ax.set_ylabel("Macro-F1 in %")
    f1_ax.set_ylim(0.0, 100.0)
    f1_ax.set_yticks([0, 20, 40, 60, 80, 100])

    model_handles = [
        Line2D([], [], color=run["color"], linewidth=1.5, label=model_name)
        for model_name, run in RUNS.items()
    ]
    style_handles = [
        Line2D([], [], color="0.25", linestyle="-", linewidth=1.2,
               label="Training"),
        Line2D([], [], color="0.25", linestyle="--", linewidth=1.2,
               label="Validierung"),
        Line2D([], [], color="0.25", marker="o", markerfacecolor="white",
               linestyle="none", markersize=5, label="Checkpoint"),
    ]
    figure.legend(
        handles=model_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=4,
        frameon=False,
        columnspacing=0.75,
        handlelength=1.35,
        handletextpad=0.35,
        borderaxespad=0.0,
    )
    figure.legend(
        handles=style_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.795),
        ncol=3,
        frameon=False,
        columnspacing=0.9,
        handlelength=1.5,
        handletextpad=0.4,
        borderaxespad=0.0,
    )
    figure.subplots_adjust(
        left=0.09, right=0.985, bottom=0.205, top=0.675, wspace=0.31
    )
    return figure, documentation


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure, documentation = build_figure()
    # Drawing first catches layout/font problems without producing a raster
    # preview.  Omitting bbox_inches='tight' preserves the exact 15 cm width.
    figure.canvas.draw()
    figure.savefig(OUTPUT_PATH, bbox_inches=None, pad_inches=0)
    plt.close(figure)

    provenance_path = OUTPUT_DIR / "ehunam_training_curves_provenance.json"
    provenance_path.write_text(
        json.dumps(
            {
                "figure": str(OUTPUT_PATH.relative_to(ROOT)),
                "width_cm": 15,
                "font": "STIXGeneral",
                "font_size_tex_pt": 12,
                "smoothing": False,
                "interpolation": False,
                "runs": documentation,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Saved: {OUTPUT_PATH}")
    print(f"Saved: {provenance_path}")
    for run in documentation:
        print(
            f"{run['model']}: {run['run_id']}, fold "
            f"{run['loso_test_subject'].upper()}, seed {run['seed']}, "
            f"checkpoint epoch {run['checkpoint_epoch']}, "
            f"{run['epochs_recorded']} epochs recorded"
        )


if __name__ == "__main__":
    main()
