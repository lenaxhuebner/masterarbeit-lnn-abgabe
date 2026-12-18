"""Shared paths, styling and helpers for dataset visualizations."""

from pathlib import Path
import os

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter
import numpy as np

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["axes.unicode_minus"] = False


DATASET_PATH = Path("data/processed/toy/toy_dataset.npz")

INTERPOLATED_DATASET_PATH = Path("data/processed/toy/toy_dataset_interpolated.npz")

FIGURE_DIR = Path("figures/toy")

STRONG_IRREGULAR_FIGURE_DIR = FIGURE_DIR / "strong_irregular"

FIXED_DURATION_FIGURE_DIR = FIGURE_DIR / "fixed_duration_3s"

REGULAR_3S_DATASET_PATH = Path(
    "data/processed/toy/toy_dataset_regular_3s.npz"
)

MODERATE_3S_DATASET_PATH = Path(
    "data/processed/toy/toy_dataset_irregular_3s.npz"
)

MODERATE_3S_VARIABLE_NOISE0P3_DATASET_PATH = Path(
    "data/processed/toy/toy_dataset_irregular_3s_variable_noise0p3.npz"
)

STRONG_3S_DATASET_PATH = Path(
    "data/processed/toy/toy_dataset_strong_irregular_3s.npz"
)

CLASS_EXAMPLES_PATH = FIGURE_DIR / "toy_dataset_class_examples.pdf"

STRONG_CLASS_EXAMPLES_PATH = (
    STRONG_IRREGULAR_FIGURE_DIR / "toy_dataset_strong_irregular_class_examples.pdf"
)

DELTA_TIMES_PATH = FIGURE_DIR / "toy_dataset_delta_times.pdf"

STRONG_DELTA_TIMES_PATH = (
    STRONG_IRREGULAR_FIGURE_DIR
    / "toy_dataset_strong_irregular_delta_times.pdf"
)

SAMPLING_COMPARISON_PATH = FIGURE_DIR / "toy_dataset_sampling_comparison.pdf"

INTERPOLATION_EXAMPLE_PATH = FIGURE_DIR / "toy_dataset_interpolation_example.pdf"

IRREGULARITY_COMPARISON_PATH = (
    STRONG_IRREGULAR_FIGURE_DIR / "toy_dataset_irregularity_comparison.pdf"
)

RUNNING_SIGNAL_COMPARISON_PATH = (
    STRONG_IRREGULAR_FIGURE_DIR / "toy_dataset_running_signal_comparison.pdf"
)

MODERATE_3S_CLASS_EXAMPLES_PATH = (
    FIXED_DURATION_FIGURE_DIR / "toy_dataset_irregular_3s_class_examples.pdf"
)

MODERATE_3S_VARIABLE_NOISE0P3_PATH = (
    FIXED_DURATION_FIGURE_DIR
    / "toy_dataset_irregular_3s_variable_noise0p3.pdf"
)

MODERATE_3S_DELTA_TIMES_PATH = (
    FIXED_DURATION_FIGURE_DIR / "toy_dataset_irregular_3s_delta_times.pdf"
)

REGULAR_3S_CLASS_EXAMPLES_PATH = (
    FIXED_DURATION_FIGURE_DIR / "toy_dataset_regular_3s_class_examples.pdf"
)

STRONG_3S_CLASS_EXAMPLES_PATH = (
    FIXED_DURATION_FIGURE_DIR
    / "toy_dataset_strong_irregular_3s_class_examples.pdf"
)

STRONG_3S_DELTA_TIMES_PATH = (
    FIXED_DURATION_FIGURE_DIR
    / "toy_dataset_strong_irregular_3s_delta_times.pdf"
)

FIXED_DURATION_COMPARISON_PATH = (
    FIXED_DURATION_FIGURE_DIR
    / "toy_dataset_irregularity_comparison_3s.pdf"
)

PLOT_COLORS = [
    "#009682",  # KIT-Gruen
    "#4664AA",  # KIT-Blau
    "#8CB63C",  # KIT-Maigruen
    "#A22223",  # KIT-Rot
    "#A3107C",  # KIT-Purpur
    "#23A1E0",  # KIT-Cyan
    "#000000",  # Schwarz als neutrale Zusatzfarbe
    "#8C8C8C",  # Grau fuer weitere Linien
]

CONTINUOUS_REFERENCE_POINTS = 2000


def _ascii_tick_label(value: float, _position: int) -> str:
    """Format tick labels with an ASCII hyphen instead of a Unicode minus."""
    return f"{value:g}"


def use_ascii_tick_labels(ax: plt.Axes) -> None:
    """Apply thesis/LaTeX-friendly tick labels to both axes."""
    formatter = FuncFormatter(_ascii_tick_label)
    ax.xaxis.set_major_formatter(formatter)
    ax.yaxis.set_major_formatter(formatter)


def limits_with_padding(values: np.ndarray, padding_fraction: float = 0.05) -> tuple[float, float]:
    """Compute axis limits with a small visual padding."""
    min_value = float(np.min(values))
    max_value = float(np.max(values))
    value_range = max_value - min_value

    if value_range == 0:
        padding = 1.0
    else:
        padding = value_range * padding_fraction

    return min_value - padding, max_value + padding


def show_y_tick_labels(ax: plt.Axes) -> None:
    """Keep y-axis numbers visible even when axes share the same y-scale."""
    ax.tick_params(axis="y", labelleft=True)


THESIS_LAYOUTS = {
    "toy_dataset_irregular_3s_variable_noise0p3.pdf": "classes",
    "toy_dataset_irregular_3s_variable_noise0p3_3x2.pdf": "classes_3x2",
    "toy_dataset_irregularity_comparison_3s.pdf": "sampling",
    "toy_dataset_time_critical_weak_signal_cues.pdf": "time_critical",
    "toy_dataset_time_critical.pdf": "time_critical_strict",
    "toy_dataset_sine_frequency_strong_irregular_3s.pdf": "frequency",
    "toy_dataset_sine_frequency_extreme_irregular_3s.pdf": "frequency",
    "csi_regular_example.pdf": "csi_regular",
    "csi_mc1_05_example.pdf": "csi_mc1_05",
    "sampling_irregular.pdf": "sampling_irregular",
    "window_length_analysis.pdf": "window_lengths",
    "window_quality_analysis.pdf": "window_quality",
    "model_comparison_irregular_3s_variable_noise0p3_parameter_budget_20k_train100pct_200epochs.pdf": "toy_model_comparison",
    "model_comparison_regular_3s_variable_noise0p3_parameter_budget_20k_train100pct_200epochs.pdf": "toy_model_comparison",
    "model_comparison_strong_irregular_3s_variable_noise0p3_parameter_budget_20k_train100pct_200epochs.pdf": "toy_model_comparison",
    "model_comparison_sine_frequency_strong_irregular.pdf": "toy_model_comparison",
    "model_comparison_sine_frequency_extreme_irregular.pdf": "toy_model_comparison",
    "model_comparison_time_critical.pdf": "toy_model_comparison_time_strict",
    "model_comparison_time_critical_weak_signal_cues.pdf": "toy_model_comparison_time_weak",
    "model_comparison_frequency_irregularity_sweep.pdf": "toy_frequency_sweep",
    "loss_curves_strong_irregular_3s_variable_noise0p3_parameter_budget_20k_train100pct_200epochs.pdf": "toy_loss_curves",
    "generalization_irregular_to_strong.pdf": "toy_generalization",
    "generalization_strong_to_irregular.pdf": "toy_generalization_reverse",
}


def _thesis_layout(fig: plt.Figure, layout: str) -> None:
    """Keep selected multi-panel figures readable at their final 15 cm width."""
    fig.set_layout_engine(None)
    axes = fig.axes
    for ax in axes:
        for line in ax.get_lines():
            line.set_linewidth(.65)
            line.set_markeredgewidth(.65)
        for collection in ax.collections:
            if isinstance(collection, LineCollection):
                collection.set_linewidth(.65)
    # The figure legends are rebuilt with fewer columns at the final font size.
    for legend in list(fig.legends):
        legend.remove()
    if layout in ("classes", "classes_3x2"):
        columns = 3 if layout == "classes_3x2" else 2
        fig.set_size_inches(15 / 2.54, (10.5 if columns == 3 else 14) / 2.54)
        fig.subplots_adjust(left=.105, right=.98,
                            bottom=.24 if columns == 3 else .18,
                            top=.94 if columns == 3 else .91,
                            hspace=.40 if columns == 3 else .32,
                            wspace=.14 if columns == 3 else .12)
        activity_names = {
            "standing": "Stehen",
            "walking_slow": "Langsames Gehen",
            "walking_fast": "Schnelles Gehen",
            "running": "Laufen",
            "stairs_up": "Treppe hinaufgehen",
            "stairs_down": "Treppe hinuntergehen",
        }
        for i, ax in enumerate(axes):
            class_id, separator, name = ax.get_title().partition(": ")
            if name in activity_names:
                ax.set_title(f"{class_id}{separator}{activity_names[name]}")
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.tick_params(axis="y", labelleft=(i % columns == 0))
        handles, labels = axes[0].get_legend_handles_labels()
        labels = [name.replace("sensor_", "Kanal ") for name in labels]
        legend = fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.55, .01),
                   ncol=6, frameon=False, columnspacing=.55, handlelength=1.,
                   handletextpad=.4)
        for line in legend.get_lines():
            line.set_linewidth(2.5)
        fig.supxlabel("Zeit in s", y=.12 if columns == 3 else .075)
        fig.supylabel("Synthetischer Signalwert", x=.015)
        if fig._suptitle is not None:
            fig._suptitle.remove()
            fig._suptitle = None
    elif layout == "sampling":
        for collection in axes[1].collections:
            if isinstance(collection, LineCollection):
                collection.set_linewidth(.35)
        for line in axes[2].get_lines():
            if line.get_marker() not in (None, "None", "", " "):
                line.set_markersize(1.5)
                line.set_markeredgewidth(.4)
        fig.set_size_inches(15 / 2.54, 12.5 / 2.54)
        axes[0].set_position([.13, .64, .35, .24])
        axes[1].set_position([.69, .64, .29, .24])
        axes[2].set_position([.09, .24, .89, .22])
        axes[0].set_title(r"$\mathrm{Zeitabst\ddot{a}nde}$")
        axes[0].set_xlabel(r"$\Delta t$ in s")
        axes[1].set_title("Messzeitpunkte")
        # Preserve the counts from the original event labels.
        old_labels = [tick.get_text() for tick in axes[1].get_yticklabels()]
        names = ["reg.", "mod.", "stark"] if len(old_labels) == 3 else ["mod.", "stark"]
        labels = [f"{name} ($n={old.split('(')[-1].split()[0]}$)"
                  for name, old in zip(names, old_labels)]
        axes[1].set_yticks(axes[1].get_yticks(), labels)
        axes[2].set_title("Sinussignal und Abtastung")
        handles, labels = axes[2].get_legend_handles_labels()
        if axes[2].get_legend() is not None:
            axes[2].get_legend().remove()
        legend = fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.54, .005),
                            ncol=2, frameon=False, columnspacing=1.2, handlelength=1.8)
        for line in legend.get_lines():
            line.set_linewidth(2.5)
        if fig._suptitle is not None:
            fig._suptitle.remove()
            fig._suptitle = None
    elif layout == "toy_frequency_sweep":
        height_cm = 11.3
        fig.set_size_inches(15 / 2.54, height_cm / 2.54)
        handles, labels = axes[0].get_legend_handles_labels()
        for i, ax in enumerate(axes):
            if ax.get_legend() is not None:
                ax.get_legend().remove()
            if i < 2:
                ax.set_position([.08 + .49 * i, 6.9 / height_cm, .40, 3.645 / height_cm])
                ax.set_xlabel("")
                ax.set_ylabel("")
            else:
                ax.set_position([.14, 1.3 / height_cm, .70, 3.375 / height_cm])
            for line in ax.get_lines():
                line.set_markersize(3.)
                line.set_markeredgewidth(.6)
            for collection in ax.collections:
                if not isinstance(collection, LineCollection):
                    collection.set_sizes([7.])
                    collection.set_linewidth(.3)
        labels = [label.replace("CfC AutoNCP", "CfC-AutoNCP") for label in labels]
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.53, 5.2 / height_cm),
                   ncol=3, frameon=False, columnspacing=1.2, handlelength=1.5)
        axes[2].set_title("Abtastungseigenschaften")
        for ax, color in ((axes[2], "#0072B2"), (axes[3], "#D55E00")):
            for line in ax.get_lines():
                line.set_color(color)
            ax.tick_params(axis="y", labelcolor=color)
            ax.yaxis.label.set_color(color)
        axes[2].set_ylabel("Mittlere Paketanzahl", color="#0072B2")
        axes[3].set_ylabel(r"Variationskoeffizient $\Delta t$", color="#D55E00")
        fig._suptitle.remove()
        fig._suptitle = None
    elif layout in ("toy_generalization", "toy_generalization_reverse"):
        from matplotlib.lines import Line2D
        height_cm = 8.3
        fig.set_size_inches(15 / 2.54, height_cm / 2.54)
        handles, _ = axes[0].get_legend_handles_labels()
        for i, ax in enumerate(axes):
            ax.set_position([.08 + .49 * i, .35 * 9.5 / height_cm,
                             .41, .44 * 9.5 / height_cm])
            ax.set_ylabel("")
            ax.set_xticks(ax.get_xticks(), ["CfC-AutoNCP", "LSTM"])
            if ax.get_legend() is not None:
                ax.get_legend().remove()
            for collection in ax.collections:
                collection.set_sizes([12.])
                collection.set_linewidth(.4)
        handles.append(Line2D([0], [0], marker="o", color="none", markersize=3.5,
                              markerfacecolor="#8C8C8C", markeredgecolor="black"))
        labels = (["Stark irregulärer Testsplit", "Irregulärer Testdatensatz", "Einzelner Seed"]
                  if layout == "toy_generalization_reverse" else
                  ["Irregulärer Testsplit", "Stark irregulärer Testdatensatz", "Einzelner Seed"])
        fig.legend(handles, labels,
                   loc="lower center", bbox_to_anchor=(.53, .005 * 9.5 / height_cm), ncol=1,
                   frameon=False, labelspacing=.25, handlelength=1.5)
        fig._suptitle.remove()
        fig._suptitle = None
    elif layout == "toy_loss_curves":
        from matplotlib.lines import Line2D
        fig.set_size_inches(15 / 2.54, 10.5 / 2.54)
        for i, ax in enumerate(axes):
            row, column = divmod(i, 2)
            ax.set_position([.10 + .47 * column, .59 - .39 * row, .40, .29])
            ax.set_xlabel("Epoche" if row == 1 else "")
            ax.set_ylabel("Verlust" if column == 0 else "")
            if ax.get_legend() is not None:
                ax.get_legend().remove()
        handles = [
            Line2D([0], [0], color="#777777", linewidth=1.8, linestyle="-"),
            Line2D([0], [0], color="#777777", linewidth=1.8, linestyle="--"),
        ]
        fig.legend(handles, ["Training", "Validierung"], loc="lower center",
                   bbox_to_anchor=(.54, .005), ncol=2, frameon=False,
                   handlelength=1.8, columnspacing=1.5)
        if fig._suptitle is not None:
            fig._suptitle.remove()
            fig._suptitle = None
    elif layout in {
        "toy_model_comparison_time_strict",
        "toy_model_comparison_time_weak",
    }:
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch

        fig.set_size_inches(15 / 2.54, 8.5 / 2.54)
        axes[0].set_position([.14, .25, .84, .70])
        fig.legend(
            handles=[
                Patch(
                    facecolor="#B0B0B0",
                    edgecolor="black",
                    label="Mittelwert",
                ),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="none",
                    markersize=3.5,
                    markerfacecolor="#8C8C8C",
                    markeredgecolor="black",
                    label="Einzelner Trainingslauf",
                ),
            ],
            loc="lower center",
            bbox_to_anchor=(.53, .015),
            ncol=2,
            frameon=False,
            columnspacing=1.5,
        )
        if fig._suptitle is not None:
            fig._suptitle.remove()
            fig._suptitle = None
    elif layout == "toy_model_comparison":
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        fig.set_size_inches(15 / 2.54, 8.5 / 2.54)
        for i, ax in enumerate(axes):
            ax.set_position([.075 + .50 * i, .30, .405, .53])
            labels = [tick.get_text().replace("CfC AutoNCP", "CfC-\nAutoNCP")
                      for tick in ax.get_xticklabels()]
            ax.set_xticks(ax.get_xticks(), labels, rotation=0, ha="center")
            for collection in ax.collections:
                collection.set_sizes([12.])
                collection.set_linewidth(.4)
        fig.legend(handles=[
            Line2D([0], [0], marker="o", color="none", markersize=3.5,
                   markerfacecolor="#8C8C8C", markeredgecolor="black", label="Einzelner Seed"),
            Patch(facecolor="#B0B0B0", edgecolor="black", label="Mittelwert")],
            loc="lower center", bbox_to_anchor=(.53, .015), ncol=2,
            frameon=False, columnspacing=1.5)
        title = fig._suptitle.get_text().replace("irregulaerer", "irregulärer")
        fig.suptitle(title, y=.99)
    elif layout == "window_quality":
        fig.set_size_inches(15 / 2.54, 11 / 2.54)
        for i, ax in enumerate(axes):
            ax.set_position([.18, .61 - .47 * i, .80, .29])
    elif layout == "window_lengths":
        height_cm = 19.3
        fig.set_size_inches(15 / 2.54, height_cm / 2.54)
        for i, ax in enumerate(axes[:15]):
            activity, duration_index = divmod(i, 5)
            ax.set_position([.15 + .28 * activity, (15.8 - 3 * duration_index) / height_cm,
                             .245, 1.725 / height_cm])
            title = ax.get_title()
            duration = title.split(" s")[0]
            count = title.split(" | ")[1].split()[0].replace(",", "")
            ax.set_title(f"{duration.replace('.', ',')} s; n={count}")
            ax.set_xlabel("")
            ax.set_ylabel("Subträger" if activity == 0 else "")
            ax.set_yticks([50, 200])
            ax.tick_params(axis="y", labelleft=(activity == 0))
            half = float(duration) / 2
            ax.set_xticks([-half, 0, half],
                          [f"{-half:g}".replace(".", ","), "0", f"{half:g}".replace(".", ",")])
            ax.get_xticklabels()[0].set_horizontalalignment("left")
            ax.get_xticklabels()[-1].set_horizontalalignment("right")
        for i, name in enumerate(("Aktivität S", "Aktivität W", "Aktivität F")):
            fig.text(.2725 + .28 * i, .985, name, ha="center", va="top")
        axes[-1].set_position([.26, 1.85 / height_cm, .63, .345 / height_cm])
        axes[-1].set_xticks([-3, 0, 3])
        fig.supxlabel("Zeit relativ zur Fenstermitte in s", y=2.6 / height_cm)
        fig._suptitle.remove()
        fig._suptitle = None
    elif layout == "sampling_irregular":
        fig.set_size_inches(15 / 2.54, 6.5 / 2.54)
        axes[0].set_position([.15, .23, .83, .62])
        axes[0].set_title("")
        axes[0].set_xlabel("Zeitabstand in ms")
        if fig._suptitle is not None:
            fig._suptitle.remove()
            fig._suptitle = None
    elif layout in ("csi_regular", "csi_mc1_05"):
        if layout == "csi_mc1_05":
            axes[0].set_title("CSI-Amplitude")
            for ax in axes:
                for line in ax.get_lines():
                    line.set_linewidth(.2)
                for collection in ax.collections:
                    if isinstance(collection, LineCollection):
                        collection.set_linewidth(.2)
        fig.set_size_inches(15 / 2.54, 12 / 2.54)
        axes[0].set_position([.16, .57, .82, .25])
        axes[1].set_position([.16, .17, .82, .25])
        axes[1].set_ylabel(r"$\Delta t$ in ms")
        axes[1].set_title("Paketabstände")
        if layout == "csi_mc1_05":
            # A few long gaps otherwise hide the dense sub-2-ms distribution.
            for collection in list(axes[1].collections):
                if isinstance(collection, LineCollection):
                    collection.remove()
            if axes[1].get_legend() is not None:
                axes[1].get_legend().remove()
            fig.set_size_inches(15 / 2.54, 12.3 / 2.54)
            axes[0].set_position([.16, .73, .82, 2.55 / 12.3])
            axes[1].set_position([.16, .425, .82, 2.4 / 12.3])
            axes[1].set_title("Zeitabstände")
            axes[1].set_xlabel("")
            points = axes[1].collections[0].get_offsets()
            zoom = fig.add_axes([.16, .12, .82, 2.4 / 12.3], sharex=axes[1])
            zoom.scatter(points[:, 0], points[:, 1], s=4, alpha=.5,
                         color=PLOT_COLORS[0], edgecolors="none", rasterized=True)
            zoom.set_ylim(0, 5)
            zoom.set_title(r"Zeitabstände (0$-$5 ms)")
            zoom.set_ylabel(r"$\Delta t$ in ms")
            zoom.set_xlabel("Zeit in s")
            zoom.grid(True, alpha=.25)
            use_ascii_tick_labels(zoom)
            for collection in axes[1].collections:
                collection.set_alpha(.5)
        if axes[1].get_legend() is not None:
            for text in axes[1].get_legend().get_texts():
                text.set_text(text.get_text().replace("größte", "oberste"))
        handles, labels = axes[0].get_legend_handles_labels()
        axes[0].get_legend().remove()
        if layout == "csi_regular":
            fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.54, .005),
                       ncol=4, frameon=False, columnspacing=.8, handlelength=1.1,
                       handletextpad=.4)
        for collection in axes[1].collections:
            if not isinstance(collection, LineCollection):
                collection.set_sizes([4.])
        # Keep the recording details, with a line break suitable for 15 cm.
        details = fig._suptitle.get_text().split("\n")[1].split(" | ")
        if layout == "csi_mc1_05":
            details = [detail for detail in details if not detail.startswith("ungültige Zeitstempel:")]
        heading = ("EHUNAM: reguläre Abtastung" if layout == "csi_regular"
                   else "EHUNAM: MC1_05, Person a, Empfänger 1")
        if layout == "csi_regular":
            fig.suptitle(heading + "\n" + " | ".join(details[:2])
                         + "\n" + " | ".join(details[2:]), y=.99)
        else:
            fig._suptitle.remove()
            fig._suptitle = None
    elif layout == "frequency":
        # Remove 8 mm below the legend while retaining all physical plot sizes.
        height_cm = 12.7
        def y_position(value):
            return (value * 13.5 - .8) / height_cm
        fig.set_size_inches(15 / 2.54, height_cm / 2.54)
        axes[6].remove()
        axes[7].remove()
        for i, ax in enumerate(axes[:6]):
            row, column = divmod(i, 2)
            ax.set_position([.12 + .46 * column, y_position(.757 - .27 * row),
                             .40, .15 * 13.5 / height_cm])
            # Keep the original frequency and number of observed packets.
            old_title = ax.get_title()
            frequency = old_title.split("Frequenz: ")[1].split(" Hz")[0]
            count = old_title.split("(")[1].split()[0]
            ax.set_title(f"{frequency} Hz, {count} Messpunkte")
            ax.set_xlabel("Zeit in s" if row == 2 else "")
            ax.set_ylabel("Signalwert" if column == 0 else "")
            ax.tick_params(axis="y", labelleft=(column == 0))
            for collection in ax.collections:
                collection.set_sizes([5.])
                collection.set_linewidth(.3)
        handles, labels = axes[0].get_legend_handles_labels()
        legend = fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.53, y_position(.053)),
                            ncol=2, frameon=False, columnspacing=1., handlelength=1.5,
                            markerscale=2.)
        for line in legend.get_lines():
            line.set_linewidth(2.5)
        if fig._suptitle is not None:
            fig._suptitle.remove()
            fig._suptitle = None
    elif layout in ("time_critical", "time_critical_strict"):
        height_cm = 7.3 if layout == "time_critical_strict" else 8.5
        vertical_scale = 8.5 / height_cm
        fig.set_size_inches(15 / 2.54, height_cm / 2.54)
        # Retain only the two signal views; remove the deviation and boxplot.
        axes[1].remove()
        axes[3].remove()
        axes[0].set_position([.095, .35 * vertical_scale, .43, .43 * vertical_scale])
        axes[2].set_position([.56, .35 * vertical_scale, .43, .43 * vertical_scale])
        axes[0].set_title("Messwerte nach Index")
        axes[2].set_title("Messwerte auf Zeitachse")
        axes[0].set_ylabel("Signalwert")
        axes[2].sharey(axes[0])
        axes[2].set_ylabel("")
        axes[2].tick_params(axis="y", labelleft=False)
        handles, labels = axes[0].get_legend_handles_labels()
        legend = fig.legend(handles, labels,
                            loc="lower center", bbox_to_anchor=(.53, .005 * vertical_scale), ncol=3,
                            frameon=False, columnspacing=1., handlelength=1.3,
                            labelspacing=.25, borderpad=.2)
        for line in legend.get_lines():
            line.set_linewidth(2.5)
        if fig._suptitle is not None:
            fig._suptitle.remove()
            fig._suptitle = None
    else:
        raise ValueError(layout)
    font_family = (
        "STIXGeneral"
        if layout in {
            "toy_model_comparison_time_strict",
            "toy_model_comparison_time_weak",
        }
        else "cmr10"
    )
    math_font_family = (
        "stix"
        if layout in {
            "toy_model_comparison_time_strict",
            "toy_model_comparison_time_weak",
        }
        else "cm"
    )
    for text in fig.findobj(Text):
        # cmr10 has no Unicode umlaut slots; use Computer Modern math accents.
        value = text.get_text()
        for char, replacement in [("ä", r"$\ddot{a}$"), ("ö", r"$\ddot{o}$"),
                                  ("ü", r"$\ddot{u}$"), ("Ä", r"$\ddot{A}$")]:
            value = value.replace(char, replacement)
        text.set_text(value)
        text.set_fontfamily(font_family)
        text.set_math_fontfamily(math_font_family)
        text.set_fontsize(12)


def save_figure(fig: plt.Figure, output_path: Path) -> Path:
    """Save a figure in the vector-based PDF format."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = output_path.with_suffix(".pdf")
    layout = THESIS_LAYOUTS.get(pdf_path.name)
    if layout is None:
        fig.savefig(pdf_path)
    else:
        with plt.rc_context({"font.family": "serif", "font.serif": ["cmr10"],
                             "font.size": 12, "mathtext.fontset": "cm",
                             "axes.unicode_minus": False, "pdf.fonttype": 42}):
            _thesis_layout(fig, layout)
            fig.savefig(pdf_path)
    return pdf_path
