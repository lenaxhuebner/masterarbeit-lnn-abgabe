"""Plot the subject-wise EHUNAM LOSO comparison from stored test results.

For every model and test subject, the bar height is the arithmetic mean of
the available test Macro-F1 scores. LSTM and CfC variants use seeds 1, 2,
and 3; LTC uses seed 1. Error bars show one sample standard deviation
(ddof=1) when multiple seeds are available. A model is included only when
every run required for its intended comparison is present and internally
consistent.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ehunam-loso-comparison-mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "figures/ehunam/loso_model_comparison"
PDF_PATH = OUTPUT_DIR / "ehunam_loso_model_comparison.pdf"
CSV_PATH = OUTPUT_DIR / "ehunam_loso_model_comparison_values.csv"
PROVENANCE_PATH = OUTPUT_DIR / "ehunam_loso_model_comparison_provenance.json"

SUBJECTS = tuple("abcdefg")
THREE_SEEDS = (1, 2, 3)

MODEL_SPECS = {
    "LSTM": {
        "color": "#4664AA",  # KIT-Blau
        "marker": "o",
        "subjects": SUBJECTS,
        "seeds": THREE_SEEDS,
        "path": lambda subject, seed: (
            ROOT
            / "results/ehunam/runs/weekend_lstm_aggregation_search/"
            / "final_loso_seeds123"
            / f"fold_test_{subject}"
            / f"lstm_seed{seed}_*_summary.json"
        ),
    },
    "CfC": {
        "color": "#009682",  # KIT-Gruen
        "marker": "s",
        "subjects": SUBJECTS,
        "seeds": THREE_SEEDS,
        "path": lambda subject, seed: (
            ROOT
            / "results/ehunam/runs/final_mlp_cfc_fixed_lr_loso_seeds123"
            / f"fold_test_{subject}"
            / f"cfc_seed{seed}_*_summary.json"
        ),
    },
    "CfC-AutoNCP": {
        "color": "#8CB63C",  # KIT-Maigruen
        "marker": "D",
        "subjects": SUBJECTS,
        "seeds": THREE_SEEDS,
        "path": lambda subject, seed: (
            ROOT
            / "results/ehunam/runs/"
            / "final_mlp_cfc_autoncp_fixed_lr_loso_seed_major"
            / f"seed_{seed}"
            / f"fold_test_{subject}"
            / f"cfc_autoncp_seed{seed}_*_summary.json"
        ),
    },
    "LTC": {
        "color": "#A3107C",  # KIT-Purpur
        "marker": "^",
        "subjects": SUBJECTS,
        "seeds": (1,),
        "path": lambda subject, seed: (
            ROOT
            / "results/ehunam/runs/final_mlp_ltc_fixed_lr_loso_seed_major"
            / f"seed_{seed}"
            / f"fold_test_{subject}"
            / f"ltc_seed{seed}_*_summary.json"
        ),
    },
}

# Means already documented in the existing LOSO summaries and the combined
# AutoNCP evaluation. They are validation targets, not plotting inputs.
DOCUMENTED_MEANS = {
    "LSTM": {
        "a": 0.6143963702124539,
        "b": 0.5826832281954997,
        "c": 0.5556995715058123,
        "d": 0.5962590693745096,
        "e": 0.5960170514180491,
        "f": 0.6095917324988825,
        "g": 0.5652535079566952,
    },
    "CfC": {
        "a": 0.5069253620248813,
        "b": 0.5269029401938516,
        "c": 0.49172919180737784,
        "d": 0.5096857006156189,
        "e": 0.5336287217034502,
        "f": 0.5611935236799236,
        "g": 0.46652923632600596,
    },
    "CfC-AutoNCP": {
        "a": 0.3619035314731513,
        "b": 0.3015402857163733,
        "c": 0.3211128612801857,
        "d": 0.3598091146298437,
        "e": 0.31109783132213655,
        "f": 0.3669618094152532,
        "g": 0.2443566937056645,
    },
}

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


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_summary(pattern: Path) -> Path | None:
    """Resolve one exact individual-run summary from a wildcard path."""
    matches = sorted(pattern.parent.glob(pattern.name))
    if not matches:
        return None
    if len(matches) != 1:
        raise RuntimeError(f"Expected one summary for {pattern}, found {matches}")
    return matches[0]


def validate_selected_checkpoint(summary_path: Path, summary: dict) -> None:
    """Verify that the stored test score belongs to the min-loss checkpoint."""
    history_path = summary_path.with_name(f"{summary['run_id']}_history.csv")
    if not history_path.exists():
        raise FileNotFoundError(history_path)
    with history_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    selected = min(rows, key=lambda row: float(row["val_loss"]))
    if int(selected["epoch"]) != int(summary["best_epoch"]):
        raise RuntimeError(f"Checkpoint epoch mismatch in {summary_path}")
    if not np.isclose(float(selected["val_loss"]), summary["best_val_loss"]):
        raise RuntimeError(f"Checkpoint loss mismatch in {summary_path}")


def collect_model(model_name: str, spec: dict) -> tuple[dict, list[str]]:
    """Collect complete three-seed results or report all missing runs."""
    missing: list[str] = []
    summaries: dict[str, list[tuple[Path, dict]]] = {}
    for subject in spec["subjects"]:
        summaries[subject] = []
        for seed in spec["seeds"]:
            path = resolve_summary(spec["path"](subject, seed))
            if path is None:
                missing.append(f"{model_name}: subject {subject.upper()}, seed {seed}")
                continue
            summary = json.loads(path.read_text(encoding="utf-8"))
            if summary["dataset_metadata"]["outer_test_subject"] != subject:
                raise RuntimeError(f"Wrong test subject in {path}")
            if int(summary["seed"]) != seed:
                raise RuntimeError(f"Wrong seed in {path}")
            validate_selected_checkpoint(path, summary)
            summaries[subject].append((path, summary))
    return summaries, missing


def aggregate_complete_models() -> tuple[dict, dict, list[str]]:
    """Aggregate only models whose intended evaluation is complete."""
    included: dict[str, dict] = {}
    sources: dict[str, list[dict]] = {}
    omissions: list[str] = []

    for model_name, spec in MODEL_SPECS.items():
        summaries, missing = collect_model(model_name, spec)
        if missing:
            omissions.extend(missing)
            continue

        included[model_name] = {}
        sources[model_name] = []
        for subject, runs in summaries.items():
            values = np.asarray(
                [run["test_f1_macro"] for _, run in runs], dtype=float
            )
            mean = float(values.mean())
            std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            included[model_name][subject] = {
                "mean": mean,
                "sample_std": std,
                "values": values.tolist(),
            }
            if model_name in DOCUMENTED_MEANS and not np.isclose(
                mean, DOCUMENTED_MEANS[model_name][subject], atol=1e-12, rtol=0
            ):
                raise RuntimeError(
                    f"Documented mean mismatch for {model_name}, "
                    f"subject {subject.upper()}: calculated {mean}, expected "
                    f"{DOCUMENTED_MEANS[model_name][subject]}"
                )
            for path, run in runs:
                sources[model_name].append(
                    {
                        "subject": subject.upper(),
                        "seed": int(run["seed"]),
                        "run_id": run["run_id"],
                        "test_f1_macro": float(run["test_f1_macro"]),
                        "summary": str(path.relative_to(ROOT)),
                        "sha256": sha256(path),
                    }
                )
    return included, sources, omissions


def write_values_csv(results: dict) -> None:
    with CSV_PATH.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["model", "test_subject", "n_seeds", "mean_percent", "sample_std_percent"]
        )
        for model_name, subject_results in results.items():
            for subject in MODEL_SPECS[model_name]["subjects"]:
                values = subject_results[subject]
                writer.writerow(
                    [
                        model_name,
                        subject.upper(),
                        len(values["values"]),
                        f"{100 * values['mean']:.6f}",
                        f"{100 * values['sample_std']:.6f}",
                    ]
                )


def plot(results: dict) -> None:
    figure, axis = plt.subplots(figsize=(15 / 2.54, 7.0 / 2.54))
    x_positions = np.arange(len(SUBJECTS), dtype=float)
    included_models = list(results)
    group_width = 0.72
    bar_width = group_width / len(included_models)
    offsets = (
        np.arange(len(included_models)) - (len(included_models) - 1) / 2
    ) * bar_width

    for offset, model_name in zip(offsets, included_models):
        spec = MODEL_SPECS[model_name]
        model_subjects = spec["subjects"]
        indices = np.asarray([SUBJECTS.index(subject) for subject in model_subjects])
        means = np.asarray(
            [results[model_name][subject]["mean"] for subject in model_subjects]
        ) * 100
        stds = np.asarray(
            [results[model_name][subject]["sample_std"] for subject in model_subjects]
        ) * 100
        axis.bar(
            x_positions[indices] + offset,
            means,
            yerr=None if len(spec["seeds"]) == 1 else stds,
            width=bar_width * 0.9,
            color=spec["color"],
            edgecolor="white",
            linewidth=0.6,
            error_kw={
                "ecolor": "0.2",
                "elinewidth": 1.0,
                "capsize": 2.5,
                "capthick": 1.0,
            },
            label=model_name,
            zorder=3,
        )

    axis.set_xlim(-0.5, len(SUBJECTS) - 0.5)
    axis.set_ylim(0, 100)
    axis.set_xticks(x_positions, [subject.upper() for subject in SUBJECTS])
    axis.set_yticks([0, 20, 40, 60, 80, 100])
    axis.set_xlabel("Testperson")
    axis.set_ylabel("Test-Macro-F1 in %")
    axis.grid(axis="y", alpha=0.2, linewidth=0.6, zorder=0)
    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.24),
        ncol=len(included_models),
        frameon=False,
        columnspacing=1.1,
        handletextpad=0.45,
        borderaxespad=0,
    )
    figure.subplots_adjust(left=0.125, right=0.985, bottom=0.22, top=0.79)
    figure.canvas.draw()
    figure.savefig(PDF_PATH, bbox_inches=None, pad_inches=0)
    plt.close(figure)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results, sources, omissions = aggregate_complete_models()
    required_complete = {"LSTM", "CfC", "CfC-AutoNCP"}
    if not required_complete.issubset(results):
        raise RuntimeError(
            f"Missing required complete models: {required_complete - set(results)}"
        )

    write_values_csv(results)
    plot(results)
    PROVENANCE_PATH.write_text(
        json.dumps(
            {
                "figure": str(PDF_PATH.relative_to(ROOT)),
                "width_cm": 15,
                "font": "STIXGeneral",
                "font_size_tex_pt": 12,
                "metric": "test_f1_macro from minimum-validation-loss checkpoint",
                "aggregation": {
                    "LSTM, CfC, CfC-AutoNCP": (
                        "mean and sample standard deviation across seeds 1, 2, 3"
                    ),
                    "LTC": "seed 1; no across-seed error bar",
                },
                "included_models": list(results),
                "omitted_runs": omissions,
                "documented_means_check": "passed",
                "results": results,
                "sources": sources,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Saved: {PDF_PATH}")
    print(f"Saved: {CSV_PATH}")
    print(f"Saved: {PROVENANCE_PATH}")
    print("Included models:", ", ".join(results))
    if omissions:
        print("Omitted incomplete runs:")
        for omission in omissions:
            print(f"  - {omission}")
    print("\nmodel\tsubject\tmean_percent\tsample_std_percent")
    for model_name, subject_results in results.items():
        for subject in MODEL_SPECS[model_name]["subjects"]:
            row = subject_results[subject]
            print(
                f"{model_name}\t{subject.upper()}\t"
                f"{100 * row['mean']:.6f}\t{100 * row['sample_std']:.6f}"
            )


if __name__ == "__main__":
    main()
