"""Create PDF-only WISDOM result figures from stored validation results."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures/wisdom/experiment_summary"
SOURCES = [
    "results/wisdom/nfsfi_architecture_multiseed/comparison.json",
    "results/wisdom/time_packet_loss/aggregate.json",
    "results/wisdom/loss_augmented_training/evaluation/aggregate.json",
]
FS = 12 * 72 / 72.27
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"],
    "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS,
    "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
    "mathtext.fontset": "stix", "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
})
COLORS = ["#0072B2", "#009E73", "#D55E00", "#8B5BA6"]
REPS = ["amplitude", "zscore", "differences"]
TITLES = ["Urspr" + r"$\ddot{\mathrm{u}}$" + "ngliche Amplituden",
          "Standardisierte Amplituden", "Amplitudendifferenzen"]
CASES = ["gru64", "gru98", "cfc_real", "cfc_constant"]
LABELS = ["GRU64", "GRU98", "CfC: echte Zeiten", "CfC: konstante Zeiten"]
MARKERS = ["o", "s", "^"]


def save(fig, name):
    # Check text extents without creating any raster preview.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for legend in fig.legends:
        legend_box = legend.get_window_extent(renderer)
        texts = legend.get_texts()
        for i, text in enumerate(texts):
            for other in texts[i + 1:]:
                if text.get_window_extent(renderer).overlaps(other.get_window_extent(renderer)):
                    raise ValueError("Overlapping legend texts")
        for ax in fig.axes:
            for label in (ax.xaxis.label, ax.yaxis.label):
                if label.get_text() and label.get_window_extent(renderer).overlaps(legend_box):
                    raise ValueError(f"Axis label overlaps legend: {label.get_text()!r}")
    for item in fig.findobj(matplotlib.text.Text):
        if item.get_visible() and item.get_text():
            b = item.get_window_extent(renderer)
            if not fig.bbox.contains(b.x0, b.y0) or not fig.bbox.contains(b.x1, b.y1):
                raise ValueError(f"Text outside figure: {item.get_text()!r}")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches=None, pad_inches=0)
    plt.close(fig)


def model_comparison(data):
    fig, axes = plt.subplots(3, 1, figsize=(15 / 2.54, 14 / 2.54), sharex=True)
    for ax, rep, title in zip(axes, REPS, TITLES):
        for y, (case, color) in enumerate(zip(CASES, COLORS)):
            values = np.array([next(r["macro_f1"] for r in data["rows"]
                if r["representation"] == rep and r["case"] == case and r["seed"] == seed)
                for seed in (1, 2, 3)]) * 100
            ax.errorbar(values.mean(), y, xerr=values.std(ddof=1), fmt="D",
                        color=color, ms=5, capsize=3, lw=1.4, zorder=3)
            for seed, (value, marker) in enumerate(zip(values, MARKERS)):
                ax.scatter(value, y + (seed - 1) * .16, marker=marker,
                           s=25, facecolors="none", edgecolors=color, zorder=4)
        ax.set_yticks(range(4), LABELS)
        ax.set_ylim(3.5, -.6)
        ax.set_title(title, loc="left", pad=6)
        ax.grid(axis="x", alpha=.2)
    axes[-1].set(xlim=(75, 96), xticks=[75, 80, 85, 90, 95],
                 xlabel="Validierungs-Macro-F1 in %")
    handles = [Line2D([], [], marker=m, color=".3", linestyle="none",
                     markerfacecolor="none", label=f"Seed {i}")
               for i, m in enumerate(MARKERS, 1)]
    handles += [Line2D([], [], marker="D", color=".3", label=r"Mittelwert $\pm$ SD")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(.5, .005), columnspacing=1.5)
    fig.subplots_adjust(left=.36, right=.98, top=.95, bottom=.25, hspace=.52)
    save(fig, "wisdom_model_input_comparison")


def paired_time(data):
    fig, ax = plt.subplots(figsize=(15 / 2.54, 5.8 / 2.54))
    for y, rep in enumerate(REPS):
        values = np.array([r["macro_f1_pp"] for r in data["paired_time_differences"]
                           if r["representation"] == rep])
        ax.errorbar(values.mean(), y, xerr=values.std(ddof=1), fmt="D",
                    color="#009682", ms=6, capsize=4, lw=1.5)
        for seed, (value, marker) in enumerate(zip(values, MARKERS)):
            ax.scatter(value, y + (seed - 1) * .16, marker=marker,
                       s=32, facecolors="none", edgecolors=".3", zorder=4)
    ax.axvline(0, color=".4", ls="--", lw=1, zorder=0)
    ax.set_yticks(range(3), ["Amplitude", "Standardisiert", "Differenzen"])
    ax.set(ylim=(2.55, -.55), xlim=(-2.5, 2.7), xticks=[-2, -1, 0, 1, 2],
           xlabel="Differenz im Validierungs-Macro-F1 in %")
    ax.grid(axis="x", alpha=.15)
    handles = [Line2D([], [], marker=m, color=".3", linestyle="none",
                     markerfacecolor="none", label=f"Seed {i}")
               for i, m in enumerate(MARKERS, 1)]
    handles += [Line2D([], [], marker="D", color="#009682", label=r"Mittelwert $\pm$ SD")]
    fig.legend(handles=handles, loc="lower center", ncol=4,
               bbox_to_anchor=(.5, .005), frameon=False,
               columnspacing=.9, handlelength=1.3, handletextpad=.4)
    fig.subplots_adjust(left=.26, right=.88, top=.97, bottom=.48)
    save(fig, "wisdom_paired_time_effect")


def packet_loss(clean, augmented):
    fig, axes = plt.subplots(2, 1, figsize=(15 / 2.54, 9.5 / 2.54), sharex=True, sharey=True)
    rates = [0, .1, .3, .5, .7]
    for ax, pattern, title in zip(axes, ["iid", "block"],
                                  [r"Zuf$\ddot{\mathrm{a}}$llige Verluste", "Blockverluste"]):
        for rows, color, marker_filled in [
            (clean, "#009682", False),
            (augmented, "#005A4E", True),
        ]:
            for condition, policy, ls, marker in [
                ("measured_seconds", "measured", "-", "o"),
                ("constant_seconds", "constant", "--", "s")]:
                selected = []
                for rate in rates:
                    matches = [r for r in rows if r["training_condition"] == condition
                        and r["inference_policy"] == policy and r["loss_rate"] == rate
                        and r["pattern"] == (pattern if rate else "none")]
                    assert len(matches) == 1
                    selected.append(matches[0])
                means = np.array([r["accuracy_mean"] for r in selected]) * 100
                sd = np.array([r["accuracy_std"] for r in selected]) * 100
                ax.plot(
                    np.array(rates) * 100,
                    means,
                    color=color,
                    ls=ls,
                    marker=marker,
                    markerfacecolor=color if marker_filled else "white",
                    markeredgecolor=color,
                    ms=4,
                    lw=1.5,
                )
                ax.fill_between(np.array(rates)*100, means-sd, means+sd, color=color, alpha=.10)
        ax.set_title(title, loc="left")
        ax.set(ylim=(80, 100), yticks=[80, 85, 90, 95, 100])
        ax.grid(alpha=.2)
    axes[-1].set(xlabel="Paketverlust in %", xticks=[0, 10, 30, 50, 70])
    handles = [
        Line2D([], [], color="none", marker="o", markerfacecolor="white",
               markeredgecolor="#009682", label="Ohne Verlusttraining"),
        Line2D([], [], color="none", marker="o", markerfacecolor="#005A4E",
               markeredgecolor="#005A4E", label="Mit Verlusttraining"),
        Line2D([], [], color=".3", ls="-", label=r"Echte $\Delta t$"),
        Line2D([], [], color=".3", ls="--", label=r"Konstante $\Delta t$"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2,
               bbox_to_anchor=(.5, .005), frameon=False)
    fig.supylabel("Validierungsgenauigkeit in %", x=.025, y=.60, fontsize=FS)
    fig.subplots_adjust(left=.13, right=.98, top=.93, bottom=.34, hspace=.30)
    save(fig, "wisdom_packet_loss_training")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data, clean, augmented = [json.loads((ROOT / p).read_text()) for p in SOURCES]
    assert data["total_completed"] == 36
    model_comparison(data)
    paired_time(data)
    packet_loss(clean["rows"], augmented["rows"])
    (OUT / "provenance.json").write_text(json.dumps({
        "sources": {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in SOURCES},
        "width_cm": 15, "font": "STIXGeneral", "font_size_tex_pt": 12,
        "evaluation": "validation only", "training_seeds": [1, 2, 3],
        "spread": "sample standard deviation across training seeds (ddof=1)",
    }, indent=2) + "\n")
    print(f"Created three PDF figures in {OUT}")


if __name__ == "__main__":
    main()
