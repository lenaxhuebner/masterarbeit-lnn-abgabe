"""Verify stored predictions and compare the four WISDOM 100x48 runs."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/wisdom/liquid_comparison"
RUNS = [
    ("LSTM 70→35", "har_rnn_70_35_paper100x48_seed1"),
    ("CfC 70→35", "cfc_70_35_paper100x48_seconds_seed1"),
    ("CfC-NCP 70", "cfc_ncp_70_paper100x48_seconds_seed1"),
    ("LTC 70→35", "ltc_70_35_paper100x48_seconds_seed1"),
]
NAMES = ["empty", "standing", "sitting", "sittingupdown", "jumping", "walking"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    baseline_labels, baseline_manifest = None, None
    prepared_labels = np.load(ROOT / "data/processed/wisdom/paper_shape_100x48/test_y.npy").argmax(axis=1)
    for name, folder in RUNS:
        run = ROOT / "results/wisdom/runs" / folder
        status = json.loads((run / "status.json").read_text())
        if status["stage"] != "completed":
            raise RuntimeError("Run not completed: " + folder)
        metrics = json.loads((run / "metrics.json").read_text())
        config = json.loads((run / "config.json").read_text())
        with np.load(run / "test_predictions.npz") as p:
            truth, predicted, probabilities = p["truth"], p["predicted"], p["probabilities"]
        if baseline_labels is None:
            baseline_labels = truth
            baseline_manifest = config["prepared_manifest_sha256"]
        assert config["prepared_manifest_sha256"] == baseline_manifest
        assert np.array_equal(truth, baseline_labels) and np.array_equal(truth, prepared_labels)
        assert len(truth) == 758 and np.isfinite(probabilities).all()
        assert np.array_equal(predicted, probabilities.argmax(axis=1))
        assert np.allclose(probabilities.sum(axis=1), 1.0, atol=2e-6)
        cm = confusion_matrix(truth, predicted, labels=range(6))
        accuracy = accuracy_score(truth, predicted)
        f1 = f1_score(truth, predicted, average="macro")
        assert abs(accuracy - metrics["test_accuracy_sample_weighted"]) < 1e-12
        assert abs(f1 - metrics["test_macro_f1"]) < 1e-12
        assert np.array_equal(cm, np.asarray(metrics["confusion_matrix"]))
        if folder.startswith("cfc_ncp"):
            model_folder = "cfc_ncp_70"
        elif folder.startswith("ltc"):
            model_folder = "ltc_70_35"
        elif folder.startswith("cfc_"):
            model_folder = "cfc_70_35"
        else:
            model_folder = "har_rnn_70_35"
        assert (run / model_folder / "saved_model.pb").stat().st_size > 0
        with (run / "test_per_class_metrics.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["class_id", "activity", "precision", "recall", "f1", "support"])
            writer.writeheader()
            for i, activity in enumerate(NAMES):
                v = metrics["classification_report"][str(i)]
                writer.writerow(dict(class_id=i, activity=activity, precision=v["precision"],
                                     recall=v["recall"], f1=v["f1-score"], support=int(v["support"])))
        for filename, matrix in [("test_confusion_counts.csv", cm),
                                 ("test_confusion_normalized.csv", cm / cm.sum(axis=1, keepdims=True))]:
            with (run / filename).open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["true/predicted"] + NAMES)
                for activity, values in zip(NAMES, matrix):
                    writer.writerow([activity] + values.tolist())
        checks_path = run / "verification.json"
        checks = json.loads(checks_path.read_text()) if checks_path.exists() else {}
        checks.update(test_metrics_and_confusion_recomputed=True, probabilities_finite_and_normalized=True,
                      same_prepared_manifest_as_lstm=True, test_labels_exactly_match_prepared_test=True,
                      test_windows=758, saved_model_present=True,
                      weights_match_early_stopping_best=metrics["weights_match_early_stopping_best"])
        (run / "verification.json").write_text(json.dumps(checks, indent=2) + "\n")
        rows.append({"model": name, "run": folder, "accuracy": accuracy, "macro_f1": f1,
                     "epochs": metrics["epochs"], "best_epoch": metrics["early_stopping_best_epoch"],
                     "evaluated_epoch": metrics["early_stopping_best_epoch"] if metrics["weights_match_early_stopping_best"] else metrics["epochs"],
                     "weights_match_best": metrics["weights_match_early_stopping_best"],
                     "parameters_total": config["parameters"],
                     "trainable_parameters_declared": config.get("trainable_parameters", config["parameters"] - 96),
                     "seconds": metrics["seconds"], "test_windows": len(truth)})
    report = {"runs": rows, "same_prepared_manifest_sha256": baseline_manifest,
              "same_test_labels_and_order_verified": True,
              "scope": "One seed per model, same 100x48 inputs and split; temporal models, parameter counts and time inputs differ; no claim of tuned/budget-matched comparison"}
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    with (OUT / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
