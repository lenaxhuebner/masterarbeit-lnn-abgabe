"""Finish the requested 50x50 CfC experiment without test-based tuning."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/wisdom/runs"
RUN = RUNS / "cfc_70_35_original50x50_seconds_seed1"
OUT = ROOT / "results/wisdom/cfc_comparison_50x50"


def save(name, value):
    target = OUT / name
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(target)


def main():
    global RUN, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readout", choices=["last", "mean"], default="last")
    args = parser.parse_args()
    mean = args.readout == "mean"
    if mean:
        RUN = RUNS / "cfc_70_35_original50x50_mean_seconds_seed1"
        OUT = ROOT / "results/wisdom/cfc_mean_comparison_50x50"
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
    OUT.mkdir(exist_ok=True)
    save("status.json", {"stage": "waiting_for_training", "pid": os.getpid()})
    while True:
        status_file = RUN / "status.json"
        status = json.loads(status_file.read_text()) if status_file.exists() else {}
        if status.get("stage") == "failed":
            raise RuntimeError(status)
        if status.get("stage") == "completed":
            break
        pid = json.loads((RUN / "launch.json").read_text())["pid"]
        os.kill(pid, 0)
        time.sleep(20)
    save("status.json", {"stage": "verifying_and_diagnosing", "pid": os.getpid()})
    rows = []
    truth = None
    manifest = None
    entries = [("LSTM 50×50", "har_rnn_70_35_original_seed1"),
               ("CfC letzter Zustand", "cfc_70_35_original50x50_seconds_seed1")]
    if mean:
        entries.append(("CfC Mittelwert aller Zustände", RUN.name))
        baseline_config = json.loads((RUNS / entries[1][1] / "config.json").read_text())
        mean_config = json.loads((RUN / "config.json").read_text())
        for key in ["seed", "batch_size", "max_epochs", "optimizer", "parameters", "input_shape", "prepared_manifest_sha256"]:
            assert baseline_config[key] == mean_config[key], key
        assert baseline_config["cfc"]["torch_reference_sha256"] == mean_config["cfc"]["torch_reference_sha256"]
        assert mean_config["cfc"]["readout"] == "mean"
    for label, folder in entries:
        path = RUNS / folder
        metrics = json.loads((path / "metrics.json").read_text())
        config = json.loads((path / "config.json").read_text())
        with np.load(path / "test_predictions.npz") as pred:
            y, p, probs = pred["truth"], pred["predicted"], pred["probabilities"]
            assert np.isfinite(probs).all() and np.allclose(probs.sum(axis=1), 1, atol=1e-5)
            assert np.array_equal(p, probs.argmax(axis=1))
            if truth is None:
                truth, manifest = y.copy(), config["prepared_manifest_sha256"]
                expected = np.load(ROOT / "data/processed/wisdom/original_code_50x50/test_y.npy").argmax(axis=1)
                assert np.array_equal(y, expected)
            else:
                assert np.array_equal(truth, y) and config["prepared_manifest_sha256"] == manifest
            accuracy = accuracy_score(y, p)
            f1 = f1_score(y, p, average="macro")
            assert np.isclose(accuracy, metrics["test_accuracy_sample_weighted"])
            assert np.isclose(f1, metrics["test_macro_f1"])
            assert np.array_equal(confusion_matrix(y, p, labels=list(range(6))), metrics["confusion_matrix"])
        rows.append({"model": label, "accuracy": float(accuracy), "macro_f1": float(f1),
                     "epochs": metrics["epochs"], "parameters": config["parameters"],
                     "best_epoch": metrics["early_stopping_best_epoch"],
                     "weights_match_best": metrics["weights_match_early_stopping_best"]})
    diagnostic_dir = ROOT / "results/wisdom" / ("cfc_mean_diagnostics_50x50" if mean else "cfc_diagnostics_50x50")
    with (OUT / "diagnostics.log").open("w") as log:
        subprocess.run([sys.executable, "scripts/diagnose_wisdom_cfc.py", "--variant", "original_50x50",
                        "--cfc-run", str(RUN), "--out-dir", str(diagnostic_dir)],
                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    diagnostic = json.loads((diagnostic_dir / "diagnostics.json").read_text())
    report = "# WISDOM: CfC mit ursprünglichen 50×50-Eingaben" + (" und Mittelwert aller Zustände" if mean else "") + "\n\n"
    report += "Seed 1, gleiche 1.517 Testfenster für LSTM und CfC; Kennzahlen und Fensterreihenfolge unabhängig geprüft.\n\n"
    report += "| Modell | Test-Accuracy | Macro-F1 | Epochen | Parameter gesamt |\n|---|---:|---:|---:|---:|\n"
    for row in rows:
        report += f"| {row['model']} | {row['accuracy'] * 100:.2f} % | {row['macro_f1'] * 100:.2f} % | {row['epochs']} | {row['parameters']} |\n"
    report += "\nCfC: 70→35 Zustände, Backbone 64×1, echte Paketabstände in Sekunden, erster Abstand null; "
    report += "Batchgröße 8, Adam 0,001, maximal 100 Epochen, ursprüngliches Early Stopping. "
    report += "12.285 Trainings- und 1.365 Validierungsfenster. Eingaben und Aufteilung unverändert vom Originalcode.\n\n"
    if mean:
        report += "Einzige Modelländerung: arithmetischer Mittelwert aller 50 Zustände der zweiten CfC-Schicht vor demselben Klassifikator. Identische gespeicherte Anfangsgewichte, identische Parameterzahl und Initialisierung, keine Zeitgewichtung.\n\n"
    for name, result in diagnostic["models"].items():
        tail = result["gradient_input_sensitivity"]["mean_fraction_by_last_packets"]["10"]
        report += f"{name}: {result['validation']['accuracy'] * 100:.2f} % Validierungs-Accuracy; {tail * 100:.2f} % der lokalen Gradientenmasse auf den letzten zehn Paketen (erste 64 Validierungsfenster).\n\n"
    if mean:
        baseline_diagnostic = json.loads((ROOT / "results/wisdom/cfc_diagnostics_50x50/diagnostics.json").read_text())
        baseline_tail = baseline_diagnostic["models"]["cfc"]["gradient_input_sensitivity"]["mean_fraction_by_last_packets"]["10"]
        report += f"Zum Vergleich: CfC mit letztem Zustand {baseline_tail * 100:.2f} % Gradientenmasse auf den letzten zehn Paketen. "
        report += "Der Mittelwert schafft direkte Verbindungen von früheren Zuständen zur Klassifikation; eine breitere Sensitivität beweist daher allein keine längere rekurrente Erinnerung.\n\n"
    report += "Die Sensitivität ist eine lokale Diagnose, kein allgemeiner Beweis der Gedächtniskapazität. "
    report += "Gegenüber 100×48 ändern sich Fensterlänge, Unterträger und Fensteraufteilung; es ist kein gepaarter Vergleich. "
    report += "Die 50×50-Fenster enthalten ebenfalls Aufnahmen in mehreren Splits; kein Test auf unbekannten Personen. "
    report += "Ein einzelner Seed und keine Auswahl anhand der Testwerte.\n\n"
    report += f"[Trainingsmetriken](../runs/{RUN.name}/metrics.json) · [Diagnose](../{diagnostic_dir.name}/diagnostics.json)\n"
    save("comparison.json", {"verified": True, "test_windows": len(truth), "models": rows})
    (OUT / "RESULTS.md").write_text(report)
    save("status.json", {"stage": "completed", "pid": os.getpid(), "report": str(OUT / "RESULTS.md")})


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        OUT.mkdir(exist_ok=True)
        save("status.json", {"stage": "failed", "error": repr(exc), "pid": os.getpid()})
        raise
