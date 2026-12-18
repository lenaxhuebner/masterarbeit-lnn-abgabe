"""Verify and report the requested 50x50 LSTM mean-state experiment."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/wisdom/runs"
RUN = RUNS / "har_rnn_70_35_original50x50_mean_seed1"
OUT = ROOT / "results/wisdom/lstm_mean_comparison_50x50"


def save(name, value):
    target = OUT / name
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(target)


def main():
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
    OUT.mkdir(exist_ok=True)
    save("status.json", {"stage": "waiting_for_training", "pid": os.getpid()})
    while True:
        status = json.loads((RUN / "status.json").read_text()) if (RUN / "status.json").exists() else {}
        if status.get("stage") == "failed":
            raise RuntimeError(status)
        if status.get("stage") == "completed":
            break
        os.kill(json.loads((RUN / "launch.json").read_text())["pid"], 0)
        time.sleep(20)
    save("status.json", {"stage": "verifying_and_diagnosing", "pid": os.getpid()})
    with np.load(RUN / "initial_weights.npz") as actual, np.load(OUT / "initial_weights_seed1.npz") as expected:
        assert set(actual.files) == set(expected.files)
        # Orthogonal recurrent initializers use QR, with CPU/GPU roundoff.
        errors = {k: float(np.max(np.abs(actual[k] - expected[k]))) for k in actual.files}
        assert all(np.allclose(actual[k], expected[k], rtol=1e-5, atol=1e-6) for k in actual.files)
        save("initialization_verification.json", dict(passed=True, rtol=1e-5, atol=1e-6,
             max_absolute_errors=errors, note="CPU/GPU QR roundoff in orthogonal LSTM recurrent kernels"))
    base = json.loads((RUNS / "har_rnn_70_35_original_seed1/config.json").read_text())
    config = json.loads((RUN / "config.json").read_text())
    for key in ["seed", "batch_size", "max_epochs", "optimizer", "parameters", "prepared_manifest_sha256", "input_shape"]:
        assert config[key] == base[key], key
    assert config["lstm"]["readout"] == "mean"
    truth = np.load(ROOT / "data/processed/wisdom/original_code_50x50/test_y.npy").argmax(axis=1)
    entries = [("LSTM letzter Zustand", "har_rnn_70_35_original_seed1"),
               ("LSTM Mittelwert", RUN.name),
               ("CfC letzter Zustand", "cfc_70_35_original50x50_seconds_seed1"),
               ("CfC Mittelwert", "cfc_70_35_original50x50_mean_seconds_seed1")]
    rows = []
    for label, folder in entries:
        run = RUNS / folder
        cfg = json.loads((run / "config.json").read_text())
        assert cfg["prepared_manifest_sha256"] == config["prepared_manifest_sha256"]
        metrics = json.loads((run / "metrics.json").read_text())
        with np.load(run / "test_predictions.npz") as p:
            assert np.array_equal(truth, p["truth"])
            assert np.isfinite(p["probabilities"]).all()
            assert np.allclose(p["probabilities"].sum(axis=1), 1, atol=1e-5)
            assert np.array_equal(p["predicted"], p["probabilities"].argmax(axis=1))
            acc = float(accuracy_score(truth, p["predicted"]))
            f1 = float(f1_score(truth, p["predicted"], average="macro"))
            assert np.isclose(acc, metrics["test_accuracy_sample_weighted"])
            assert np.isclose(f1, metrics["test_macro_f1"])
            assert np.array_equal(confusion_matrix(truth, p["predicted"], labels=list(range(6))), metrics["confusion_matrix"])
        rows.append(dict(model=label, accuracy=acc, macro_f1=f1, epochs=metrics["epochs"],
                         best_epoch=metrics["early_stopping_best_epoch"],
                         weights_match_best=metrics["weights_match_early_stopping_best"]))
    diagnostic_dir = ROOT / "results/wisdom/lstm_mean_diagnostics_50x50"
    with (OUT / "diagnostics.log").open("w") as log:
        subprocess.run([sys.executable, "scripts/diagnose_wisdom_cfc.py", "--variant", "original_50x50",
                        "--lstm-run", str(RUN), "--cfc-run", str(RUNS / entries[3][1]),
                        "--out-dir", str(diagnostic_dir)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    diagnostic = json.loads((diagnostic_dir / "diagnostics.json").read_text())
    report = "# WISDOM: LSTM und CfC mit Zustandsmittelwert auf50×50\n\n"
    report += "Seed1; identische1.517 Testfenster, Kennzahlen aus gespeicherten Vorhersagen unabhängig geprüft.\n\n"
    report += "| Modell | Test-Accuracy | Macro-F1 | Epochen |\n|---|---:|---:|---:|\n"
    for row in rows:
        report += f"| {row['model']} | {100 * row['accuracy']:.2f} % | {100 * row['macro_f1']:.2f} % | {row['epochs']} |\n"
    report += "\nLSTM70→35, BatchNorm, Dense6; Mittelwert aller50 Zustände der zweiten Schicht. "
    report += "Gleiche Initialisierung wie die ursprüngliche LSTM-Architektur bei Seed1, numerisch geprüft mit Toleranz für CPU/GPU-QR-Rundung;49.136 Parameter, "
    report += "Adam0,001, Batch8, maximal100 Epochen und ursprüngliches EarlyStopping. Keine Test-basierte Auswahl.\n\n"
    for name, result in diagnostic["models"].items():
        tail = result["gradient_input_sensitivity"]["mean_fraction_by_last_packets"]["10"]
        report += f"{name} mit Mittelwert: {100 * result['validation']['accuracy']:.2f} % Validierungs-Accuracy; {100 * tail:.2f} % lokaler Gradientenmasse auf den letzten zehn Paketen.\n\n"
    report += "Sensitivität auf denselben ersten64 Validierungsfenstern; die Auslese schafft direkte Wege von früheren Zuständen zur Vorhersage, kein Beweis längerer rekurrenter Erinnerung. "
    report += "Ein Seed, Fenster derselben Aufnahmen in mehreren Splits, kein Test auf unbekannten Personen. "
    report += "LSTM erhält Amplituden, CfC zusätzlich echte Paketabstände; Unterschiede zwischen Modellfamilien bleiben bestehen.\n"
    save("comparison.json", dict(verified=True, initial_weights_verified=True, test_windows=len(truth), models=rows))
    (OUT / "RESULTS.md").write_text(report)
    save("status.json", dict(stage="completed", pid=os.getpid(), report=str(OUT / "RESULTS.md")))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        OUT.mkdir(exist_ok=True)
        save("status.json", dict(stage="failed", error=repr(exc), pid=os.getpid()))
        raise
