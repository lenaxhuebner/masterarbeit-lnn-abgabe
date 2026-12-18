from dataclasses import dataclass
from pathlib import Path
import json

from src.analysis.summarize_results import MODEL_LABELS, find_latest_summaries


TRAIN25_ARCHIVE = Path("results/toy/archive/train25pct/runs")
TRAIN25_FIGURE_ARCHIVE = Path(
    "figures/toy/fixed_duration_3s/results/archive/train25pct"
)


@dataclass(frozen=True)
class ResultSet:
    title: str
    confusion_title: str
    figure_path: Path
    confusion_dir: Path
    run_dir: Path | None = None
    additional_run_dirs: tuple[Path, ...] = ()
    model_order: tuple[tuple[str, str, str], ...] = ()


RESULT_SETS = {
    "final": ResultSet(
        title="Modellvergleich ueber mehrere Seeds",
        confusion_title="Confusion Matrix",
        figure_path=Path(
            "figures/toy/results/final/model_comparisons/"
            "overview/model_comparison.pdf"
        ),
        confusion_dir=Path("figures/toy/results/confusion_matrices/overview"),
    ),
    "strong_irregular": ResultSet(
        title="Strong-irregular Datensatz: Modellvergleich",
        confusion_title="Strong-irregular Datensatz",
        figure_path=Path(
            "figures/toy/strong_irregular/results/"
            "model_comparisons/"
            "variable_duration/"
            "model_comparison_strong_irregular.pdf"
        ),
        confusion_dir=Path(
            "figures/toy/strong_irregular/results/confusion_matrices/"
            "variable_duration"
        ),
        run_dir=Path("results/toy/runs/strong_irregular_final"),
        model_order=(
            ("cfc", "irregular", "CfC"),
            ("cfc_autoncp", "irregular", "CfC AutoNCP"),
            ("cnn_lstm", "irregular", "CNN-LSTM"),
            ("lnn", "irregular", "LNN prototype"),
            ("gru", "irregular", "GRU"),
            ("gru", "interpolated", "GRU interpolated"),
        ),
    ),
    "regular_3s": ResultSet(
        title="Regulaerer 3-Sekunden-Datensatz: Modellvergleich",
        confusion_title="Regulaerer 3-Sekunden-Datensatz",
        figure_path=Path(
            "figures/toy/fixed_duration_3s/results/"
            "model_comparisons/"
            "regular/default/"
            "model_comparison_regular_3s.pdf"
        ),
        confusion_dir=Path(
            "figures/toy/fixed_duration_3s/results/confusion_matrices/"
            "regular/default/baseline"
        ),
        run_dir=Path("results/toy/runs/regular_3s_final_current_checkpoint"),
        model_order=(
            ("cfc", "regular_fixed_duration", "CfC"),
            ("cfc_autoncp", "regular_fixed_duration", "CfC AutoNCP"),
            ("cnn_lstm", "regular_fixed_duration", "CNN-LSTM"),
            ("gru", "regular_fixed_duration", "GRU"),
            ("lnn", "regular_fixed_duration", "LTC-Prototyp"),
            ("ltc", "regular_fixed_duration", "LTC"),
        ),
    ),
    "regular_3s_noise0p3": ResultSet(
        title=(
            "Regulaerer 3-Sekunden-Datensatz: noise_std=0.3"
        ),
        confusion_title=(
            "Regulaerer 3-Sekunden-Datensatz mit noise_std=0.3"
        ),
        figure_path=Path(
            "figures/toy/fixed_duration_3s/results/"
            "model_comparisons/"
            "regular/noise0p3/"
            "model_comparison_regular_3s_noise0p3.pdf"
        ),
        confusion_dir=Path(
            "figures/toy/fixed_duration_3s/results/confusion_matrices/"
            "regular/noise0p3/baseline"
        ),
        run_dir=Path("results/toy/runs/regular_3s_noise0p3_final"),
        model_order=(
            ("cfc", "regular_fixed_duration", "CfC"),
            ("cfc_autoncp", "regular_fixed_duration", "CfC AutoNCP"),
            ("cnn_lstm", "regular_fixed_duration", "CNN-LSTM"),
            ("gru", "regular_fixed_duration", "GRU"),
            ("lnn", "regular_fixed_duration", "LTC-Prototyp"),
        ),
    ),
    "regular_3s_variable_noise0p3": ResultSet(
        title=(
            "Regulaerer 3-Sekunden-Datensatz: "
            "Signalvariation und noise_std=0.3"
        ),
        confusion_title=(
            "Regulaerer 3-Sekunden-Datensatz mit "
            "Signalvariation und noise_std=0.3"
        ),
        figure_path=Path(
            "figures/toy/fixed_duration_3s/results/"
            "model_comparisons/"
            "regular/variable_noise0p3/"
            "model_comparison_regular_3s_variable_noise0p3.pdf"
        ),
        confusion_dir=Path(
            "figures/toy/fixed_duration_3s/results/confusion_matrices/"
            "regular/variable_noise0p3/baseline"
        ),
        run_dir=Path(
            "results/toy/runs/regular_3s_variable_noise0p3_final"
        ),
        model_order=(
            ("ltc", "regular_fixed_duration", "LTC"),
            ("cfc", "regular_fixed_duration", "CfC"),
            ("cfc_autoncp", "regular_fixed_duration", "CfC AutoNCP"),
            ("lstm", "regular_fixed_duration", "LSTM"),
        ),
    ),
    "regular_3s_variable_noise0p3_100epochs": ResultSet(
        title=(
            "Regulaerer 3-Sekunden-Datensatz: Signalvariation, "
            "noise_std=0.3 und Early Stopping"
        ),
        confusion_title=(
            "Regulaerer 3-Sekunden-Datensatz mit Signalvariation, "
            "noise_std=0.3 und Early Stopping"
        ),
        figure_path=Path(
            "figures/toy/fixed_duration_3s/results/"
            "model_comparisons/"
            "regular/variable_noise0p3/"
            "model_comparison_regular_3s_variable_noise0p3_100epochs.pdf"
        ),
        confusion_dir=Path(
            "figures/toy/fixed_duration_3s/results/confusion_matrices/"
            "regular/variable_noise0p3/100epochs_early_stopping"
        ),
        run_dir=Path(
            "results/toy/runs/"
            "regular_3s_variable_noise0p3_100epochs_early_stopping"
        ),
        additional_run_dirs=(
            Path(
                "results/toy/runs/"
                "regular_3s_variable_noise0p3_ltc_100epochs_early_stopping"
            ),
        ),
        model_order=(
            ("ltc", "regular_fixed_duration", "LTC"),
            ("cfc", "regular_fixed_duration", "CfC"),
            ("cfc_autoncp", "regular_fixed_duration", "CfC AutoNCP"),
            ("lstm", "regular_fixed_duration", "LSTM"),
        ),
    ),
    "regular_3s_variable_noise0p3_parameter_budget_20k": ResultSet(
        title=(
            "Regulaerer 3-Sekunden-Datensatz: "
            "Modellvergleich mit ca. 20.000 Parametern"
        ),
        confusion_title=(
            "Regulaerer 3-Sekunden-Datensatz mit ca. 20.000 Parametern"
        ),
        figure_path=Path(
            "figures/toy/fixed_duration_3s/results/"
            "model_comparisons/"
            "regular/variable_noise0p3/"
            "model_comparison_regular_3s_variable_noise0p3_"
            "parameter_budget_20k.pdf"
        ),
        confusion_dir=Path(
            "figures/toy/fixed_duration_3s/results/confusion_matrices/"
            "regular/variable_noise0p3/parameter_budget_20k"
        ),
        run_dir=Path(
            "results/toy/runs/"
            "regular_3s_variable_noise0p3_parameter_budget_20k"
        ),
        model_order=(
            ("ltc", "regular_fixed_duration", "LTC"),
            ("cfc", "regular_fixed_duration", "CfC"),
            ("cfc_autoncp", "regular_fixed_duration", "CfC AutoNCP"),
            ("lstm", "regular_fixed_duration", "LSTM"),
        ),
    ),
    "regular_3s_variable_noise0p3_parameter_budget_20k_train25pct": ResultSet(
        title=(
            "Regulaerer 3-Sekunden-Datensatz: ca. 20.000 Parameter "
            "und 25 % Trainingsdaten"
        ),
        confusion_title=(
            "Regulaerer 3-Sekunden-Datensatz mit ca. 20.000 Parametern "
            "und 25 % Trainingsdaten"
        ),
        figure_path=TRAIN25_FIGURE_ARCHIVE / (
            "model_comparisons/"
            "regular/variable_noise0p3/"
            "model_comparison_regular_3s_variable_noise0p3_"
            "parameter_budget_20k_train25pct.pdf"
        ),
        confusion_dir=TRAIN25_FIGURE_ARCHIVE / (
            "confusion_matrices/"
            "regular/variable_noise0p3/parameter_budget_20k_train25pct"
        ),
        run_dir=TRAIN25_ARCHIVE / (
            "regular_3s_variable_noise0p3_parameter_budget_20k_train25pct"
        ),
        additional_run_dirs=(
            TRAIN25_ARCHIVE
            / (
                "regular_3s_variable_noise0p3_parameter_budget_20k_"
                "train25pct_cfc_backbone64"
            ),
            TRAIN25_ARCHIVE
            / (
                "regular_3s_variable_noise0p3_parameter_budget_20k_"
                "train25pct_ltc_long_training"
            ),
        ),
        model_order=(
            ("ltc", "regular_fixed_duration", "LTC"),
            ("cfc", "regular_fixed_duration", "CfC"),
            ("cfc_autoncp", "regular_fixed_duration", "CfC AutoNCP"),
            ("lstm", "regular_fixed_duration", "LSTM"),
        ),
    ),
    "regular_3s_variable_noise0p3_parameter_budget_20k_train100pct_200epochs": ResultSet(
        title="Modellvergleich bei regulärer Abtastung",
        confusion_title=(
            "Regulaerer 3-Sekunden-Datensatz mit ca. 20.000 Parametern, "
            "100 % Trainingsdaten und bis zu 200 Epochen"
        ),
        figure_path=Path(
            "figures/toy/fixed_duration_3s/results/"
            "model_comparisons/"
            "regular/variable_noise0p3/"
            "model_comparison_regular_3s_variable_noise0p3_"
            "parameter_budget_20k_train100pct_200epochs.pdf"
        ),
        confusion_dir=Path(
            "figures/toy/fixed_duration_3s/results/confusion_matrices/"
            "regular/variable_noise0p3/"
            "parameter_budget_20k_train100pct_200epochs"
        ),
        run_dir=Path(
            "results/toy/runs/"
            "regular_3s_variable_noise0p3_parameter_budget_20k_"
            "train100pct_200epochs"
        ),
        model_order=(
            ("ltc", "regular_fixed_duration", "LTC"),
            ("cfc", "regular_fixed_duration", "CfC"),
            ("cfc_autoncp", "regular_fixed_duration", "CfC AutoNCP"),
            ("lstm", "regular_fixed_duration", "LSTM"),
        ),
    ),
    "irregular_3s_variable_noise0p3_parameter_budget_20k_train25pct": ResultSet(
        title=(
            "Irregulaerer 3-Sekunden-Datensatz: ca. 20.000 Parameter "
            "und 25 % Trainingsdaten"
        ),
        confusion_title=(
            "Irregulaerer 3-Sekunden-Datensatz mit ca. 20.000 Parametern "
            "und 25 % Trainingsdaten"
        ),
        figure_path=TRAIN25_FIGURE_ARCHIVE / (
            "model_comparisons/"
            "irregular/variable_noise0p3/"
            "model_comparison_irregular_3s_variable_noise0p3_"
            "parameter_budget_20k_train25pct.pdf"
        ),
        confusion_dir=TRAIN25_FIGURE_ARCHIVE / (
            "confusion_matrices/"
            "irregular/variable_noise0p3/parameter_budget_20k_train25pct"
        ),
        run_dir=TRAIN25_ARCHIVE / (
            "irregular_3s_variable_noise0p3_parameter_budget_20k_train25pct"
        ),
        model_order=(
            ("ltc", "irregular_fixed_duration", "LTC"),
            ("cfc", "irregular_fixed_duration", "CfC"),
            ("cfc_autoncp", "irregular_fixed_duration", "CfC AutoNCP"),
            ("lstm", "irregular_fixed_duration", "LSTM"),
        ),
    ),
    "irregular_3s_variable_noise0p3_parameter_budget_20k_train100pct_200epochs": ResultSet(
        title="Modellvergleich bei irregulärer Abtastung",
        confusion_title=(
            "Irregulaerer 3-Sekunden-Datensatz mit ca. 20.000 Parametern, "
            "100 % Trainingsdaten und bis zu 200 Epochen"
        ),
        figure_path=Path(
            "figures/toy/fixed_duration_3s/results/"
            "model_comparisons/"
            "irregular/variable_noise0p3/"
            "model_comparison_irregular_3s_variable_noise0p3_"
            "parameter_budget_20k_train100pct_200epochs.pdf"
        ),
        confusion_dir=Path(
            "figures/toy/fixed_duration_3s/results/confusion_matrices/"
            "irregular/variable_noise0p3/"
            "parameter_budget_20k_train100pct_200epochs"
        ),
        run_dir=Path(
            "results/toy/runs/"
            "irregular_3s_variable_noise0p3_parameter_budget_20k_train100pct"
        ),
        model_order=(
            ("ltc", "irregular_fixed_duration", "LTC"),
            ("cfc", "irregular_fixed_duration", "CfC"),
            ("cfc_autoncp", "irregular_fixed_duration", "CfC AutoNCP"),
            ("lstm", "irregular_fixed_duration", "LSTM"),
        ),
    ),
    "strong_irregular_3s_variable_noise0p3_parameter_budget_20k_train25pct": ResultSet(
        title=(
            "Stark irregulaerer 3-Sekunden-Datensatz: "
            "ca. 20.000 Parameter und 25 % Trainingsdaten"
        ),
        confusion_title=(
            "Stark irregulaerer 3-Sekunden-Datensatz mit "
            "ca. 20.000 Parametern und 25 % Trainingsdaten"
        ),
        figure_path=TRAIN25_FIGURE_ARCHIVE / (
            "model_comparisons/"
            "strong_irregular/variable_noise0p3/"
            "model_comparison_strong_irregular_3s_variable_noise0p3_"
            "parameter_budget_20k_train25pct.pdf"
        ),
        confusion_dir=TRAIN25_FIGURE_ARCHIVE / (
            "confusion_matrices/"
            "strong_irregular/variable_noise0p3/"
            "parameter_budget_20k_train25pct"
        ),
        run_dir=TRAIN25_ARCHIVE / (
            "strong_irregular_3s_variable_noise0p3_"
            "parameter_budget_20k_train25pct"
        ),
        model_order=(
            ("ltc", "strong_irregular_fixed_duration", "LTC"),
            ("cfc", "strong_irregular_fixed_duration", "CfC"),
            (
                "cfc_autoncp",
                "strong_irregular_fixed_duration",
                "CfC AutoNCP",
            ),
            ("lstm", "strong_irregular_fixed_duration", "LSTM"),
        ),
    ),
    "strong_irregular_3s_variable_noise0p3_parameter_budget_20k_train100pct_200epochs": ResultSet(
        title="Modellvergleich bei stark irregulärer Abtastung",
        confusion_title=(
            "Stark irregulaerer 3-Sekunden-Datensatz mit "
            "ca. 20.000 Parametern, 100 % Trainingsdaten "
            "und bis zu 200 Epochen"
        ),
        figure_path=Path(
            "figures/toy/fixed_duration_3s/results/"
            "model_comparisons/"
            "strong_irregular/variable_noise0p3/"
            "model_comparison_strong_irregular_3s_variable_noise0p3_"
            "parameter_budget_20k_train100pct_200epochs.pdf"
        ),
        confusion_dir=Path(
            "figures/toy/fixed_duration_3s/results/confusion_matrices/"
            "strong_irregular/variable_noise0p3/"
            "parameter_budget_20k_train100pct_200epochs"
        ),
        run_dir=Path(
            "results/toy/runs/"
            "strong_irregular_3s_variable_noise0p3_"
            "parameter_budget_20k_train100pct_200epochs"
        ),
        model_order=(
            ("ltc", "strong_irregular_fixed_duration", "LTC"),
            ("cfc", "strong_irregular_fixed_duration", "CfC"),
            (
                "cfc_autoncp",
                "strong_irregular_fixed_duration",
                "CfC AutoNCP",
            ),
            ("lstm", "strong_irregular_fixed_duration", "LSTM"),
        ),
    ),
    "regular_3s_train25pct_20epochs": ResultSet(
        title=(
            "Regulaerer 3-Sekunden-Datensatz: "
            "25 % Trainingsdaten, 20 Epochen"
        ),
        confusion_title=(
            "Regulaerer 3-Sekunden-Datensatz mit 25 % Trainingsdaten "
            "und 20 Epochen"
        ),
        figure_path=TRAIN25_FIGURE_ARCHIVE / (
            "model_comparisons/"
            "regular/default/"
            "model_comparison_regular_3s_train25pct_20epochs.pdf"
        ),
        confusion_dir=TRAIN25_FIGURE_ARCHIVE / (
            "confusion_matrices/"
            "regular/default/train25pct_20epochs"
        ),
        run_dir=TRAIN25_ARCHIVE / "regular_3s_train25pct",
        model_order=(
            ("cfc", "regular_fixed_duration", "CfC"),
            ("cfc_autoncp", "regular_fixed_duration", "CfC AutoNCP"),
            ("cnn_lstm", "regular_fixed_duration", "CNN-LSTM"),
            ("gru", "regular_fixed_duration", "GRU"),
            ("lnn", "regular_fixed_duration", "LTC-Prototyp"),
        ),
    ),
    "regular_3s_train25pct": ResultSet(
        title=(
            "Regulaerer 3-Sekunden-Datensatz: "
            "25 % Trainingsdaten mit Early Stopping"
        ),
        confusion_title=(
            "Regulaerer 3-Sekunden-Datensatz mit 25 % Trainingsdaten"
        ),
        figure_path=TRAIN25_FIGURE_ARCHIVE / (
            "model_comparisons/"
            "regular/default/"
            "model_comparison_regular_3s_train25pct.pdf"
        ),
        confusion_dir=TRAIN25_FIGURE_ARCHIVE / (
            "confusion_matrices/"
            "regular/default/train25pct_early_stopping"
        ),
        run_dir=TRAIN25_ARCHIVE / "regular_3s_train25pct_early_stopping",
        model_order=(
            ("cfc", "regular_fixed_duration", "CfC"),
            ("cfc_autoncp", "regular_fixed_duration", "CfC AutoNCP"),
            ("cnn_lstm", "regular_fixed_duration", "CNN-LSTM"),
            ("gru", "regular_fixed_duration", "GRU"),
            ("lnn", "regular_fixed_duration", "LTC-Prototyp"),
        ),
    ),
    "sine_frequency_strong_irregular": ResultSet(
        title="Frequenzdatensatz mit stark irregulaerer Abtastung",
        confusion_title=(
            "Frequenzdatensatz mit stark irregulaerer Abtastung"
        ),
        figure_path=Path(
            "figures/toy/frequency/results/"
            "model_comparison_sine_frequency_strong_irregular.pdf"
        ),
        confusion_dir=Path(
            "figures/toy/frequency/results/confusion_matrices"
        ),
        run_dir=Path(
            "results/toy/runs/frequency/"
            "sine_frequency_strong_irregular_3s_parameter_budget"
        ),
        model_order=(
            ("ltc", "strong_irregular_fixed_duration_frequency", "LTC"),
            ("cfc", "strong_irregular_fixed_duration_frequency", "CfC"),
            (
                "cfc_autoncp",
                "strong_irregular_fixed_duration_frequency",
                "CfC AutoNCP",
            ),
            ("lstm", "strong_irregular_fixed_duration_frequency", "LSTM"),
        ),
    ),
    "sine_frequency_extreme_irregular": ResultSet(
        title="Frequenzdatensatz mit extrem irregulaerer Abtastung",
        confusion_title=(
            "Frequenzdatensatz mit extrem irregulaerer Abtastung"
        ),
        figure_path=Path(
            "figures/toy/frequency/results/"
            "model_comparison_sine_frequency_extreme_irregular.pdf"
        ),
        confusion_dir=Path(
            "figures/toy/frequency/results/confusion_matrices"
        ),
        run_dir=Path(
            "results/toy/runs/frequency/"
            "sine_frequency_extreme_irregular_3s_parameter_budget"
        ),
        model_order=(
            ("ltc", "extreme_irregular_fixed_duration_frequency", "LTC"),
            ("cfc", "extreme_irregular_fixed_duration_frequency", "CfC"),
            (
                "cfc_autoncp",
                "extreme_irregular_fixed_duration_frequency",
                "CfC AutoNCP",
            ),
            ("lstm", "extreme_irregular_fixed_duration_frequency", "LSTM"),
        ),
    ),
    "time_critical_strict": ResultSet(
        title="Modellvergleich auf dem strikten zeitkritischen Kontrolldatensatz",
        confusion_title="Zeitkritischer Kontroll-Datensatz",
        figure_path=Path(
            "figures/toy/time_critical/results/strict/"
            "model_comparison_time_critical.pdf"
        ),
        confusion_dir=Path(
            "figures/toy/time_critical/results/strict/confusion_matrices"
        ),
        run_dir=Path("results/toy/time_critical/strict/runs"),
        model_order=(
            ("cfc_autoncp", "time_critical", "CfC AutoNCP"),
            ("lstm", "time_critical", "LSTM"),
        ),
    ),
    "time_critical_weak_signal_cues": ResultSet(
        title=(
            "Modellvergleich auf dem zeitkritischen Kontrolldatensatz "
            "mit schwachen Signalhinweisen"
        ),
        confusion_title=(
            "Zeitkritischer Datensatz mit schwachen Signalhinweisen"
        ),
        figure_path=Path(
            "figures/toy/time_critical/results/weak_signal_cues/"
            "model_comparison_time_critical_weak_signal_cues.pdf"
        ),
        confusion_dir=Path(
            "figures/toy/time_critical/results/weak_signal_cues/"
            "confusion_matrices"
        ),
        run_dir=Path("results/toy/time_critical/weak_signal_cues/runs"),
        additional_run_dirs=(
            Path("results/toy/time_critical/weak_signal_cues_200epochs/runs"),
        ),
        model_order=(
            (
                "cfc_autoncp",
                "time_critical_weak_signal_cues",
                "CfC AutoNCP",
            ),
            (
                "lstm",
                "time_critical_weak_signal_cues",
                "LSTM",
            ),
        ),
    ),
}


def load_summary(path: Path) -> dict:
    with path.open(encoding="utf-8-sig") as file:
        return json.load(file)


def load_result_summaries(name: str) -> list[tuple[str, dict]]:
    config = RESULT_SETS[name]
    if config.run_dir is None:
        summaries = find_latest_summaries()
        return [
            (label, summaries[key][1])
            for key, label in MODEL_LABELS.items()
            if key in summaries
        ]

    summaries_by_key = {}
    for run_dir in (config.run_dir, *config.additional_run_dirs):
        # Die Zeitstempel im Dateinamen sind lexikographisch sortierbar. Wenn
        # mehrere Läufe dasselbe Modell und Dataset enthalten, gewinnt dadurch
        # reproduzierbar die neueste Zusammenfassung.
        for path in sorted(run_dir.rglob("*_seeds_*_summary.json")):
            summary = load_summary(path)
            variant = summary["runs"][0]["dataset_variant"]
            summaries_by_key[(summary["model_name"], variant)] = summary

    selected = []
    for model_name, variant, label in config.model_order:
        key = (model_name, variant)
        if key in summaries_by_key:
            selected.append((label, summaries_by_key[key]))
    return selected
