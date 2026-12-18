"""Create the final NFS-Fi model-comparison figure for the thesis.

The bar heights are the equally weighted means across five target persons.
For each target person, the test Macro-F1 is first averaged across the three
training seeds. Error bars show one sample standard deviation across the five
resulting target-person means (not across all 15 individual runs).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/nfsfi-model-comparison-mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results/nfs_fi/fixed_parameters_complete_table"
OUTPUT_DIR = ROOT / "figures/nfs_fi"
PDF_PATH = OUTPUT_DIR / "nfsfi_model_comparison.pdf"
PROVENANCE_PATH = RESULTS_DIR / "nfsfi_model_comparison_provenance.json"

TARGETS = tuple(f"target_{index:02d}" for index in range(1, 6))
SEEDS = (10, 11, 12)

REPRESENTATIONS = (
    ("amplitude", "Amplituden"),
    ("amplitude_difference", "Amplitudendifferenzen"),
)

MODELS = (
    ("gru64", "GRU64", "#A22223"),
    (
        "cfc_real",
        "CfC mit tatsächlichen Abständen",
        "#009682",
    ),
    (
        "cfc_constant",
        "CfC mit konstanten Abständen",
        "#009682",
    ),
    ("cfc_autoncp", "CfC-AutoNCP", "#8CB63C"),
    ("ltc", "LTC", "#A3107C"),
)

# Published values from Table tab:nfsfi_results_overview, in percent. They are
# validation targets only; all plotted values are read from the run results.
EXPECTED_MEANS_PERCENT = {
    "amplitude": {
        "gru64": 90.61,
        "cfc_real": 89.86,
        "cfc_constant": 90.22,
        "cfc_autoncp": 89.43,
        "ltc": 89.87,
    },
    "amplitude_difference": {
        "gru64": 84.15,
        "cfc_real": 86.47,
        "cfc_constant": 85.96,
        "cfc_autoncp": 80.97,
        "ltc": 80.93,
    },
}

FONT_SIZE = 12 * 72 / 72.27
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "font.size": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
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
    """Return the SHA-256 digest used to document the figure inputs."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_results() -> tuple[dict, list[dict]]:
    """Load all 150 individual runs and aggregate them hierarchically."""
    aggregated: dict[str, dict[str, dict]] = {}
    sources: list[dict] = []

    for representation, _ in REPRESENTATIONS:
        aggregated[representation] = {}
        for model_key, _, _ in MODELS:
            target_means: list[float] = []
            target_results: dict[str, dict] = {}

            for target in TARGETS:
                seed_values: list[float] = []
                for seed in SEEDS:
                    path = (
                        RESULTS_DIR
                        / representation
                        / target
                        / f"seed_{seed}"
                        / model_key
                        / "results.json"
                    )
                    if not path.exists():
                        raise FileNotFoundError(path)
                    result = json.loads(path.read_text(encoding="utf-8"))
                    value = float(result["test_macro_f1"])
                    seed_values.append(value)
                    sources.append(
                        {
                            "representation": representation,
                            "model": model_key,
                            "target": target,
                            "seed": seed,
                            "test_macro_f1": value,
                            "path": str(path.relative_to(ROOT)),
                            "sha256": sha256(path),
                        }
                    )

                target_mean = float(np.mean(seed_values))
                target_means.append(target_mean)
                target_results[target] = {
                    "seed_values": seed_values,
                    "mean": target_mean,
                }

            mean_percent = 100 * float(np.mean(target_means))
            sample_std_percent = 100 * float(np.std(target_means, ddof=1))
            expected = EXPECTED_MEANS_PERCENT[representation][model_key]
            if round(mean_percent, 2) != expected:
                raise RuntimeError(
                    f"Mean mismatch for {representation}/{model_key}: "
                    f"calculated {mean_percent:.6f} %, table states {expected:.2f} %."
                )

            aggregated[representation][model_key] = {
                "mean_percent": mean_percent,
                "sample_std_percent": sample_std_percent,
                "target_means_percent": [100 * value for value in target_means],
                "targets": target_results,
            }

    if len(sources) != 150:
        raise RuntimeError(f"Expected 150 run results, loaded {len(sources)}.")
    return aggregated, sources


def plot(results: dict) -> None:
    """Draw the two-panel bar chart at exactly 15 cm width."""
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(15 / 2.54, 9.3 / 2.54),
        sharey=True,
    )
    x = np.arange(len(MODELS), dtype=float)

    handles = []
    for axis, (representation, panel_label) in zip(axes, REPRESENTATIONS):
        means = [
            results[representation][model_key]["mean_percent"]
            for model_key, _, _ in MODELS
        ]
        standard_deviations = [
            results[representation][model_key]["sample_std_percent"]
            for model_key, _, _ in MODELS
        ]
        colors = [color for _, _, color in MODELS]

        bars = axis.bar(
            x,
            means,
            yerr=standard_deviations,
            width=0.72,
            color=colors,
            edgecolor="black",
            linewidth=0.7,
            error_kw={
                "ecolor": "0.2",
                "elinewidth": 1.0,
                "capsize": 2.5,
                "capthick": 1.0,
            },
            zorder=3,
        )
        if not handles:
            handles = list(bars)
            handles[2].set_hatch("///")
        bars[2].set_hatch("///")
        for bar, mean in zip(bars, means):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                mean * 0.52,
                f"{mean:.1f}".replace(".", ","),
                ha="center",
                va="center",
                color="white",
                fontsize=9.5,
                zorder=4,
            )

        axis.set_title(panel_label, pad=7)
        axis.set_xlim(-0.62, len(MODELS) - 0.38)
        axis.set_ylim(0, 100)
        axis.set_xticks([])
        axis.set_yticks([0, 20, 40, 60, 80, 100])
        axis.grid(axis="y", color="0.75", alpha=0.45, linewidth=0.6, zorder=0)
        axis.tick_params(axis="x", length=0)

    axes[0].set_ylabel("Test-Macro-F1 in %")
    legend_labels = [label for _, label, _ in MODELS]
    legend = figure.legend(
        handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.025),
        ncol=2,
        frameon=False,
        columnspacing=1.05,
        handletextpad=0.45,
        borderaxespad=0,
    )
    figure.subplots_adjust(left=0.11, right=0.985, bottom=0.36, top=0.89, wspace=0.10)
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    for artist in (axes[0].yaxis.label, axes[0].title, axes[1].title, legend):
        bounds = artist.get_window_extent(renderer)
        if not (
            bounds.x0 >= 0
            and bounds.y0 >= 0
            and bounds.x1 <= figure.bbox.width
            and bounds.y1 <= figure.bbox.height
        ):
            label = artist.get_text() if hasattr(artist, "get_text") else "legend"
            raise RuntimeError(f"Clipped figure artist: {label}")
    figure.savefig(PDF_PATH, bbox_inches=None, pad_inches=0)
    plt.close(figure)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results, sources = load_results()
    plot(results)
    PROVENANCE_PATH.write_text(
        json.dumps(
            {
                "figure": str(PDF_PATH.relative_to(ROOT)),
                "width_cm": 15,
                "format": "vector PDF only",
                "font": "STIXGeneral",
                "font_size_tex_pt": 12,
                "metric": "test_macro_f1",
                "aggregation": (
                    "Arithmetic mean across seeds 10, 11, and 12 within each "
                    "target person; equal-weight mean and sample standard "
                    "deviation (ddof=1) across target persons 01 to 05."
                ),
                "table_reference": "tab:nfsfi_results_overview",
                "table_means_check": "passed after rounding to two decimals",
                "results": results,
                "sources": sources,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Saved: {PDF_PATH}")
    print(f"Saved: {PROVENANCE_PATH}")
    print("\nrepresentation\tmodel\tmean_percent\tsample_std_percent")
    for representation, _ in REPRESENTATIONS:
        for model_key, model_label, _ in MODELS:
            row = results[representation][model_key]
            print(
                f"{representation}\t{model_label}\t"
                f"{row['mean_percent']:.6f}\t"
                f"{row['sample_std_percent']:.6f}"
            )


if __name__ == "__main__":
    main()
