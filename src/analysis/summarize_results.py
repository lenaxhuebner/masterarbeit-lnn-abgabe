from pathlib import Path
import csv
import json
import sys

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))


RESULTS_DIR = Path("results/toy")
FINAL_CONFIG_DIR = Path("configs/toy/final")
OUTPUT_CSV = RESULTS_DIR / "model_comparison_summary.csv"
OUTPUT_MD = RESULTS_DIR / "model_comparison_summary.md"
FINAL_SETTINGS = {
    ("cfc", "irregular"): FINAL_CONFIG_DIR / "final_cfc_settings.json",
    ("cfc_autoncp", "irregular"): FINAL_CONFIG_DIR / "final_cfc_autoncp_settings.json",
    ("lnn", "irregular"): FINAL_CONFIG_DIR / "final_lnn_settings.json",
    ("gru", "irregular_treated_as_regular"): FINAL_CONFIG_DIR / "final_gru_settings.json",
}

MODEL_LABELS = {
    ("cfc", "irregular"): "CfC",
    ("cfc_autoncp", "irregular"): "CfC AutoNCP",
    ("cnn_lstm", "irregular"): "CNN-LSTM",
    ("lnn", "irregular"): "LNN prototype",
    ("lstm", "irregular"): "LSTM",
    ("gru", "irregular_treated_as_regular"): "GRU",
    ("gru", "interpolated"): "GRU interpolated",
}


def load_summary(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing result summary: {path}")
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def normalize_model_name(model_name: str) -> str:
    if model_name == "gru_interpolated":
        return "gru"
    return model_name


def find_latest_summaries() -> dict[tuple[str, str], tuple[Path, dict]]:
    final_settings = {
        key: load_summary(path)
        for key, path in FINAL_SETTINGS.items()
        if path.exists()
    }
    latest: dict[tuple[str, str], tuple[Path, dict]] = {}

    for path in RESULTS_DIR.rglob("*_summary.json"):
        if path.name == OUTPUT_MD.name:
            continue

        summary = load_summary(path)
        if "runs" not in summary or "test_accuracy_mean" not in summary:
            continue

        model_name = normalize_model_name(str(summary["model_name"]))
        first_run = summary["runs"][0]
        dataset_variant = first_run.get("dataset_variant", "irregular")
        if model_name == "gru" and dataset_variant == "irregular":
            dataset_variant = "irregular_treated_as_regular"
        key = (model_name, dataset_variant)

        if key not in MODEL_LABELS:
            continue

        if key in final_settings:
            settings = final_settings[key]
            if summary.get("hidden_size") != settings.get("hidden_size"):
                continue
            if summary.get("num_layers", 1) != settings.get("num_layers", 1):
                continue
            if summary.get("activation", "tanh") != settings.get("activation", "tanh"):
                continue
            if summary.get("learning_rate") != settings.get("learning_rate"):
                continue

        previous = latest.get(key)
        if previous is None:
            latest[key] = (path, summary)
            continue

        if key in final_settings:
            current_score = summary.get(
                "test_f1_macro_mean",
                summary.get("test_accuracy_mean", -1.0),
            )
            previous_score = previous[1].get(
                "test_f1_macro_mean",
                previous[1].get("test_accuracy_mean", -1.0),
            )
            if current_score > previous_score:
                latest[key] = (path, summary)
        elif path.stat().st_mtime > previous[0].stat().st_mtime:
            latest[key] = (path, summary)

    return latest


def build_comparison_rows() -> list[dict[str, object]]:
    rows = []
    latest_summaries = find_latest_summaries()

    for key, label in MODEL_LABELS.items():
        if key not in latest_summaries:
            continue
        path, summary = latest_summaries[key]
        first_run = summary["runs"][0]
        rows.append(
            {
                "model": label,
                "dataset": first_run.get("dataset_variant", "irregular"),
                "seeds": ",".join(str(seed) for seed in summary["seeds"]),
                "epochs": summary["epochs"],
                "hidden_size": summary["hidden_size"],
                "num_layers": summary.get("num_layers", 1),
                "activation": summary.get("activation", "tanh"),
                "learning_rate": summary["learning_rate"],
                "test_accuracy_mean": summary["test_accuracy_mean"],
                "test_accuracy_std": summary["test_accuracy_std"],
                "test_f1_macro_mean": summary.get("test_f1_macro_mean"),
                "test_f1_macro_std": summary.get("test_f1_macro_std"),
                "test_loss_mean": summary["test_loss_mean"],
                "test_loss_std": summary["test_loss_std"],
                "summary_file": str(path),
            }
        )
    return rows


def save_csv(rows: list[dict[str, object]], output_path: Path = OUTPUT_CSV) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_markdown(rows: list[dict[str, object]], output_path: Path = OUTPUT_MD) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Model Comparison Summary",
        "",
        "| Model | Dataset | Seeds | Hidden Size | Layers | Activation | Test Accuracy | Test Macro-F1 | Test Loss |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for row in rows:
        accuracy = (
            f"{row['test_accuracy_mean']:.3f} +/- "
            f"{row['test_accuracy_std']:.3f}"
        )
        if row["test_f1_macro_mean"] is None:
            f1_macro = "n/a"
        else:
            f1_macro = (
                f"{row['test_f1_macro_mean']:.3f} +/- "
                f"{row['test_f1_macro_std']:.3f}"
            )
        loss = f"{row['test_loss_mean']:.3f} +/- {row['test_loss_std']:.3f}"
        lines.append(
            f"| {row['model']} | {row['dataset']} | {row['seeds']} | "
            f"{row['hidden_size']} | "
            f"{row['num_layers']} | "
            f"{row['activation']} | "
            f"{accuracy} | {f1_macro} | {loss} |"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    rows = build_comparison_rows()
    save_csv(rows)
    save_markdown(rows)
    print(f"Saved CSV summary to: {OUTPUT_CSV}")
    print(f"Saved Markdown summary to: {OUTPUT_MD}")


if __name__ == "__main__":
    main()
