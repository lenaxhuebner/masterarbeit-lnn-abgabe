"""Create thesis-ready plots for the GJWiFi packet-loss experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "lnn_har_matplotlib")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd


DEFAULT_RESULTS = Path(
    "results/gjwifi/packet_loss/e1_t04_seed1/packet_loss_subjects.csv"
)
DEFAULT_OUTPUT = Path("figures/gjwifi/packet_loss/e1_t04_seed1")
COLORS = {"lstm": "#4664AA", "cfc": "#009682"}
LABELS = {"lstm": "MLP-LSTM", "cfc": "MLP-CfC"}
LOSS_LABELS = {"iid": "Uniformer Zufallsverlust", "burst": "Burst-Verlust"}


plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "mathtext.fontset": "stix",
        "axes.formatter.use_mathtext": True,
        "font.size": 12,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "legend.fontsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    }
)


def _cm(text: str) -> str:
    for letter, base in [("ä", "a"), ("ö", "o"), ("ü", "u"), ("Ä", "A")]:
        text = text.replace(letter, r'$\ddot{\mathrm{' + base + '}}$')
    return text


def _percent(value: float, _position: int) -> str:
    return f"{value * 100:.0f}"


def _style(axis: plt.Axes, *, zero_line: bool = False) -> None:
    axis.grid(axis="y", color="#BBBBBB", alpha=0.4, linewidth=0.7)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.xaxis.set_major_formatter(FuncFormatter(_percent))
    if zero_line:
        axis.axhline(0.0, color="#333333", linewidth=0.9, linestyle="--", zorder=1)


def _condition(data: pd.DataFrame, model: str, loss_model: str) -> pd.DataFrame:
    selected = data[(data["model"] == model) & (data["loss_model"] == loss_model)]
    return selected.sort_values("loss_rate")


def plot_overview(data: pd.DataFrame, output_dir: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(15 / 2.54, 11.5 / 2.54),
                                sharex="col", sharey="row")
    for column, loss_model in enumerate(("iid", "burst")):
        absolute_axis = axes[0, column]
        change_axis = axes[1, column]
        for model in ("lstm", "cfc"):
            selected = _condition(data, model, loss_model)
            grouped = selected.groupby("loss_rate", sort=True)
            x = grouped.size().index.to_numpy(dtype=float)
            means = grouped["f1_macro_mean"].mean().to_numpy()
            stds = grouped["f1_macro_mean"].std(ddof=1).fillna(0.0).to_numpy()
            changes = grouped["f1_macro_change_from_clean"].mean().to_numpy()
            change_stds = (
                grouped["f1_macro_change_from_clean"].std(ddof=1).fillna(0.0).to_numpy()
            )
            absolute_axis.plot(
                x,
                means,
                marker="o",
                markersize=3,
                linewidth=1.3,
                color=COLORS[model],
                label=LABELS[model],
                zorder=3,
            )
            absolute_axis.fill_between(
                x,
                means - stds,
                means + stds,
                color=COLORS[model],
                alpha=0.27,
                linewidth=0.6,
                edgecolor=COLORS[model],
            )
            change_axis.plot(
                x,
                100.0 * changes,
                marker="o",
                markersize=3,
                linewidth=1.3,
                color=COLORS[model],
                label=LABELS[model],
                zorder=3,
            )
            change_axis.fill_between(
                x,
                100.0 * (changes - change_stds),
                100.0 * (changes + change_stds),
                color=COLORS[model],
                alpha=0.27,
                linewidth=0.6,
                edgecolor=COLORS[model],
            )
        absolute_axis.set_title(LOSS_LABELS[loss_model])
        absolute_axis.set_ylabel("Test-Macro-F1 in %" if column == 0 else "")
        absolute_axis.yaxis.set_major_formatter(FuncFormatter(_percent))
        absolute_axis.set_ylim(0.35, 0.65)
        absolute_axis.set_yticks(np.arange(0.35, 0.651, 0.05))
        _style(absolute_axis)

        change_axis.set_xlabel("Entfernte Pakete in %")
        change_axis.set_ylabel(
            _cm("Änderung gegenüber 0 %\nin Prozentpunkten") if column == 0 else ""
        )
        change_axis.set_ylim(-11.0, 4.0)
        _style(change_axis, zero_line=True)

    figure.legend(*axes[0, 0].get_legend_handles_labels(), ncol=2,
                  loc="upper center", bbox_to_anchor=(.55, .99), frameon=False)
    for axis in axes.flat:
        axis.set_xlim(0.0, 0.5)
        axis.set_xticks(np.arange(0.0, 0.51, 0.1))
    figure.subplots_adjust(left=.17, right=.985, bottom=.14, top=.84,
                           wspace=.14, hspace=.35)
    _save(figure, output_dir, "packet_loss_robustness_overview")


def plot_paired_advantage(data: pd.DataFrame, output_dir: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(15 / 2.54, 8 / 2.54), sharey=True)
    rng = np.random.default_rng(42)
    for axis, loss_model in zip(axes, ("iid", "burst")):
        subset = data[data["loss_model"] == loss_model]
        pivot = subset.pivot(
            index="subject", columns=["loss_rate", "model"], values="f1_macro_mean"
        )
        rates = sorted(subset["loss_rate"].unique())
        differences = []
        for rate in rates:
            values = 100.0 * (pivot[(rate, "cfc")] - pivot[(rate, "lstm")])
            differences.append(values.to_numpy())
            jitter = rng.normal(0.0, 0.004, size=len(values))
            axis.scatter(
                np.full(len(values), rate) + jitter,
                values,
                s=9,
                color="#555555",
                alpha=0.85,
                linewidth=0,
                zorder=2,
            )
        means = np.asarray([values.mean() for values in differences])
        axis.plot(
            rates,
            means,
            color="#7A3E9D",
            marker="D",
            linewidth=1.3,
            markersize=3.5,
            label=_cm("Mittelwert über Personen"),
            zorder=3,
        )
        axis.set_title(LOSS_LABELS[loss_model])
        axis.set_xlabel("Entfernte Pakete in %")
        axis.set_xticks([rate for rate in rates if rate in (0, .3, .5, .7, .9)])
        _style(axis, zero_line=True)
    axes[0].set_ylabel("CfC minus LSTM\nin Macro-F1-Prozentpunkten")
    figure.suptitle(
        "Gepaarter Modellunterschied je LOSO-Testperson",
        fontsize=12,
        y=0.995,
    )
    figure.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
                  bbox_to_anchor=(.55, .94), frameon=False)
    figure.subplots_adjust(left=.17, right=.985, bottom=.22, top=.69,
                           wspace=.14)
    _save(figure, output_dir, "packet_loss_paired_cfc_advantage")


def plot_absolute_only(data: pd.DataFrame, output_dir: Path, source: Path) -> None:
    """Save the upper row separately, preserving all original values and bands."""
    size = 12 * 72 / 72.27
    style = {key: size for key in (
        "font.size", "axes.titlesize", "axes.labelsize", "legend.fontsize",
        "xtick.labelsize", "ytick.labelsize")}
    values = []
    with plt.rc_context(style):
        figure, axes = plt.subplots(1, 2, figsize=(15 / 2.54, 6.3 / 2.54), sharey=True)
        for axis, loss_model in zip(axes, ("iid", "burst")):
            for model, color, label in (("lstm", "#002D4C", "LSTM"),
                                         ("cfc", "#CC6600", "CfC")):
                selected = _condition(data, model, loss_model)
                selected = selected[selected["loss_rate"] <= .5]
                grouped = selected.groupby("loss_rate", sort=True)
                x = grouped.size().index.to_numpy(dtype=float)
                means = grouped["f1_macro_mean"].mean().to_numpy()
                stds = grouped["f1_macro_mean"].std(ddof=1).fillna(0.).to_numpy()
                axis.plot(x, means, marker="o", markersize=3, linewidth=1.3,
                          color=color, label=label, zorder=3)
                axis.fill_between(x, means-stds, means+stds, color=color,
                                  alpha=.27, linewidth=.6, edgecolor=color)
                for rate, mean, sd, count in zip(x, means, stds, grouped.size()):
                    values.append(dict(model=model, loss_model=loss_model,
                        loss_rate=float(rate), mean=float(mean), subject_sd=float(sd), subjects=int(count)))
            # Keep the condition labels; omit the overall figure heading.
            axis.set_title(LOSS_LABELS[loss_model], pad=6)
            axis.set_ylim(.38, .64)
            axis.set_xticks([0, .1, .2, .3, .4, .5])
            axis.set_xlim(-.01, .51)
            axis.set_xlabel("Entfernte Pakete in %")
            axis.yaxis.set_major_formatter(FuncFormatter(_percent))
            _style(axis)
        axes[0].set_ylabel("Macro-F1 in %")
        legend = figure.legend(*axes[0].get_legend_handles_labels(), ncol=2,
            loc="lower center", bbox_to_anchor=(.55, .005), frameon=False)
        figure.subplots_adjust(left=.13, right=.985, bottom=.42, top=.87, wspace=.14)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        for axis in axes:
            for text in (axis.xaxis.label, axis.yaxis.label, axis.title):
                if text.get_text():
                    box = text.get_window_extent(renderer)
                    assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= figure.bbox.width and box.y1 <= figure.bbox.height
                    assert not box.overlaps(legend.get_window_extent(renderer))
        _save(figure, output_dir, "packet_loss_robustness_absolute")
    provenance = {
        "source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "width_cm": 15, "height_cm": 6.3, "font": "Computer Modern Roman",
        "font_size_tex_pt": 12, "colors": {"lstm": "#002D4C", "cfc": "#CC6600"},
        "heading": None, "loss_rate_range": [0, .5], "rows": values,
        "spread": "Sample SD over subject means, identical to upper row of original overview",
    }
    (output_dir / "packet_loss_robustness_absolute_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n")


def _save(figure: plt.Figure, output_dir: Path, name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_dir / f"{name}.pdf")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--absolute-only", action="store_true",
                        help="Save only a new PDF of the upper row, without an overall title")
    args = parser.parse_args()
    data = pd.read_csv(args.results)
    required = {
        "model",
        "subject",
        "loss_model",
        "loss_rate",
        "f1_macro_mean",
        "f1_macro_change_from_clean",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing columns in {args.results}: {sorted(missing)}")
    if args.absolute_only:
        plot_absolute_only(data, args.output_dir, args.results)
    else:
        plot_overview(data, args.output_dir)
        plot_paired_advantage(data, args.output_dir)
    print(f"Saved packet-loss figures to {args.output_dir}")


if __name__ == "__main__":
    main()
