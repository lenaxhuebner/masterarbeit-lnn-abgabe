"""Run and verify the requested LSTM/CfC mean-state lower-rate comparison."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/wisdom/runs"
OUT = ROOT / "results/wisdom/lower_lr_comparison_50x50"
ENTRIES = [
    ("lstm", "har_rnn_70_35_original50x50_mean_lr3e4_seed1", "har_rnn_70_35_original50x50_mean_seed1"),
    ("cfc", "cfc_70_35_original50x50_mean_seconds_lr3e4_seed1", "cfc_70_35_original50x50_mean_seconds_seed1"),
]


def save(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def compare():
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
    truth = np.load(ROOT / "data/processed/wisdom/original_code_50x50/test_y.npy").argmax(axis=1)
    rows, checks = [], {}
    for temporal, folder, baseline in ENTRIES:
        base_cfg = json.loads((RUNS / baseline / "config.json").read_text())
        cfg = json.loads((RUNS / folder / "config.json").read_text())
        check = {k: cfg[k] == base_cfg[k] for k in ["seed", "batch_size", "max_epochs", "parameters", "input_shape", "prepared_manifest_sha256", "variant", "hidden_sizes"]}
        optimizer = json.loads(json.dumps(cfg["optimizer"]))
        base_optimizer = json.loads(json.dumps(base_cfg["optimizer"]))
        lr = optimizer["config"].pop("learning_rate")
        base_lr = base_optimizer["config"].pop("learning_rate")
        check["only_optimizer_learning_rate_changed"] = optimizer == base_optimizer and np.isclose(lr, 0.0003) and np.isclose(base_lr, 0.001)
        check["same_mean_readout"] = cfg[temporal]["readout"] == base_cfg[temporal]["readout"] == "mean"
        if temporal == "cfc":
            check["same_reference_weights"] = cfg["cfc"]["torch_reference_sha256"] == base_cfg["cfc"]["torch_reference_sha256"]
        else:
            with np.load(RUNS / folder / "initial_weights.npz") as actual, np.load(RUNS / baseline / "initial_weights.npz") as original:
                check["same_initial_weights_with_roundoff_tolerance"] = set(actual.files) == set(original.files) and all(np.allclose(actual[k], original[k], rtol=1e-5, atol=1e-6) for k in actual.files)
        assert all(check.values()), (temporal, check)
        checks[temporal] = {key: bool(value) for key, value in check.items()}
        for name, runfolder, rate in [("0,001", baseline, 0.001), ("0,0003", folder, 0.0003)]:
            run = RUNS / runfolder
            metrics = json.loads((run / "metrics.json").read_text())
            with np.load(run / "test_predictions.npz") as p:
                assert np.array_equal(p["truth"], truth)
                assert np.isfinite(p["probabilities"]).all() and np.allclose(p["probabilities"].sum(axis=1), 1, atol=1e-5)
                assert np.array_equal(p["predicted"], p["probabilities"].argmax(axis=1))
                acc = float(accuracy_score(truth, p["predicted"]))
                f1 = float(f1_score(truth, p["predicted"], average="macro"))
                assert np.isclose(acc, metrics["test_accuracy_sample_weighted"])
                assert np.isclose(f1, metrics["test_macro_f1"])
                assert np.array_equal(confusion_matrix(truth, p["predicted"], labels=list(range(6))), metrics["confusion_matrix"])
            rows.append(dict(model=temporal, learning_rate=rate, rate_label=name, accuracy=acc,
                macro_f1=f1, epochs=metrics["epochs"], evaluated_epoch=metrics["early_stopping_best_epoch"] if metrics["weights_match_early_stopping_best"] else metrics["epochs"]))
    save(OUT / "verification.json", dict(passed=True, checks=checks, test_windows=len(truth)))
    save(OUT / "comparison.json", dict(verified=True, models=rows))
    diagnostic_dir = ROOT / "results/wisdom/lower_lr_diagnostics_50x50"
    with (OUT / "diagnostics.log").open("w") as log:
        subprocess.run([sys.executable, "scripts/diagnose_wisdom_cfc.py", "--variant", "original_50x50",
            "--lstm-run", str(RUNS / ENTRIES[0][1]), "--cfc-run", str(RUNS / ENTRIES[1][1]),
            "--out-dir", str(diagnostic_dir)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    diagnostics = json.loads((diagnostic_dir / "diagnostics.json").read_text())
    report = "# WISDOM: kleinere Lernrate für LSTM und CfC\n\n"
    report += "Beide Modelle verwenden Mittelwertbildung über alle50 Zustände der zweiten Schicht, dieselben50×50-Eingaben und1.517 Testfenster. Seed1.\n\n"
    report += "| Modell | Lernrate | Test-Accuracy | Macro-F1 | Epochen | Ausgewertete Epoche |\n|---|---:|---:|---:|---:|---:|\n"
    for row in rows:
        report += f"| {row['model'].upper()} | {row['rate_label']} | {100 * row['accuracy']:.2f} % | {100 * row['macro_f1']:.2f} % | {row['epochs']} | {row['evaluated_epoch']} |\n"
    report += "\nEinzige gewählte Änderung innerhalb einer Modellfamilie ist die Adam-Lernrate0,001→0,0003. "
    report += "Gleiche Initialisierung (LSTM mit Toleranz für CPU/GPU-Rundung), Seed, Architektur, Daten und übrige Optimierereinstellungen. "
    report += "Batch8, maximal100 Epochen, ursprüngliches EarlyStopping. Keine Test-basierte Auswahl oder weitere automatische Optimierung.\n\n"
    for name, result in diagnostics["models"].items():
        tail = result["gradient_input_sensitivity"]["mean_fraction_by_last_packets"]["10"]
        report += f"{name.upper()} mit0,0003: Training {100 * result['train']['accuracy']:.2f} %, Validierung {100 * result['validation']['accuracy']:.2f} %; lokale Gradientenmasse letzte zehn Pakete {100 * tail:.2f} %.\n\n"
    report += "Diagnose auf Training und Validierung am neu geladenen Modell; Sensitivität auf den ersten64 Validierungsfenstern. "
    report += "Ein einzelner Seed; Aufnahmen in mehreren Splits, keine Generalisierungsprüfung auf unbekannten Personen.\n"
    (OUT / "RESULTS.md").write_text(report)


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / "status.json").exists():
        raise RuntimeError("Comparison already started; refusing to overwrite")
    # Preflight both folders before starting either training.
    for _, folder, _ in ENTRIES:
        run = RUNS / folder
        if run.exists() and any(run.iterdir()):
            raise RuntimeError("Run folder already contains artifacts: " + folder)
    completed = []
    for temporal, folder, baseline in ENTRIES:
        run = RUNS / folder
        run.mkdir(exist_ok=True)
        for name in ["run_wisdom_original.py", "wisdom_cfc_tf.py", "diagnose_wisdom_cfc.py", "run_wisdom_lower_lr.py"]:
            shutil.copy2(ROOT / "scripts" / name, run / name.replace(".py", "_snapshot.py"))
        for name in ["environment.txt", "environment.json"]:
            shutil.copy2(RUNS / baseline / name, run / name)
        command = [sys.executable, "-u", "scripts/run_wisdom_original.py", "train", "--variant", "original_50x50",
            "--temporal", temporal, "--readout", "mean", "--learning-rate", "0.0003", "--seed", "1", "--run-dir", str(run)]
        with (run / "train.log").open("w") as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            save(run / "launch.json", dict(pid=process.pid, command=command, started_at_utc=datetime.now(timezone.utc).isoformat()))
            save(OUT / "status.json", dict(stage="training", current_model=temporal, pid=os.getpid(), training_pid=process.pid, completed=completed))
            code = process.wait()
        completed.append(dict(model=temporal, returncode=code, folder=folder))
        print(json.dumps(completed[-1]), flush=True)
    if any(item["returncode"] != 0 for item in completed):
        raise RuntimeError("At least one training failed: " + json.dumps(completed))
    save(OUT / "status.json", dict(stage="verifying_and_diagnosing", pid=os.getpid(), completed=completed))
    compare()
    save(OUT / "status.json", dict(stage="completed", pid=os.getpid(), completed=completed, report=str(OUT / "RESULTS.md")))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        OUT.mkdir(exist_ok=True)
        # A second invocation must not overwrite a live/completed comparison.
        status = json.loads((OUT / "status.json").read_text()) if (OUT / "status.json").exists() else {}
        if status.get("pid") in (None, os.getpid()):
            save(OUT / "status.json", dict(stage="failed", pid=os.getpid(), error=repr(exc)))
        raise
