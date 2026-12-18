"""Run seeds 2/3 and combine existing seed 1 for WISDOM mean-state models."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/wisdom/runs"
OUT = ROOT / "results/wisdom/multiseed_comparison_50x50"


def folder(model, seed):
    prefix = "har_rnn_70_35_original50x50_mean" if model == "lstm" else "cfc_70_35_original50x50_mean_seconds"
    return f"{prefix}_lr3e4_seed{seed}"


def save(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def summarize():
    import csv
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
    # Verification uses saved predictions; no extra performance evaluation.
    data = ROOT / "data/processed/wisdom/original_code_50x50"
    truth = np.load(data / "test_y.npy").argmax(axis=1)
    rows, references = [], []
    for model in ["lstm", "cfc"]:
        baseline = json.loads((RUNS / folder(model, 1) / "config.json").read_text())
        for seed in [1, 2, 3]:
            run = RUNS / folder(model, seed)
            cfg = json.loads((run / "config.json").read_text())
            assert cfg["seed"] == seed and cfg[model]["readout"] == "mean"
            for key in ["batch_size", "max_epochs", "optimizer", "parameters", "prepared_manifest_sha256", "input_shape", "variant", "hidden_sizes"]:
                assert cfg[key] == baseline[key], (model, seed, key)
            assert np.isclose(cfg["optimizer"]["config"]["learning_rate"], 0.0003)
            assert (run / ("har_rnn_70_35" if model == "lstm" else "cfc_70_35") / "saved_model.pb").exists()
            if model == "cfc":
                references.append(cfg["cfc"]["torch_reference_sha256"])
                assert json.loads((run / "cell_parity.json").read_text())["passed"]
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
            rows.append(dict(model=model, seed=seed, accuracy=acc, macro_f1=f1, epochs=metrics["epochs"],
                evaluated_epoch=metrics["early_stopping_best_epoch"] if metrics["weights_match_early_stopping_best"] else metrics["epochs"]))
        with np.load(RUNS / folder(model, 2) / "initial_weights.npz") as a, np.load(RUNS / folder(model, 3) / "initial_weights.npz") as b:
            assert any(not np.array_equal(a[k], b[k]) for k in a.files), "Seeds must change initialization"
    assert len(set(references)) == 3, "CfC seeds must use distinct actual Torch initializations"
    # Check serialization of each new checkpoint against already saved probabilities.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import tensorflow as tf
    import wisdom_cfc_tf  # Register the CfC cell for model reload.
    x = np.load(data / "test_x.npy")[:8]
    times = np.load(data / "test_provenance.npz")["local_timestamp_us"][:8]
    delta = np.zeros(times.shape)
    delta[:, 1:] = np.diff(times, axis=1) / 1e6
    reload_errors = {}
    for seed in [2, 3]:
        for model in ["lstm", "cfc"]:
            run = RUNS / folder(model, seed)
            name = "har_rnn_70_35" if model == "lstm" else "cfc_70_35"
            checkpoint = tf.keras.models.load_model(run / name, compile=False)
            inputs = x if model == "lstm" else {"amplitudes": x, "delta_seconds": delta.astype(np.float32)[..., None]}
            actual = checkpoint(inputs, training=False).numpy()
            with np.load(run / "test_predictions.npz") as p:
                error = float(np.max(np.abs(actual - p["probabilities"][:8])))
            assert error < 1e-4, (model, seed, error)
            reload_errors[f"{model}_seed{seed}"] = error
            tf.keras.backend.clear_session()
    stats = {}
    for model in ["lstm", "cfc"]:
        selected = [r for r in rows if r["model"] == model]
        stats[model] = {key: dict(mean=float(np.mean([r[key] for r in selected])),
            sample_std=float(np.std([r[key] for r in selected], ddof=1)),
            minimum=min(r[key] for r in selected), maximum=max(r[key] for r in selected)) for key in ["accuracy", "macro_f1"]}
    save(OUT / "comparison.json", dict(verified=True, test_windows=len(truth), seeds=[1, 2, 3],
        standard_deviation="sample standard deviation across training seeds, ddof=1", rows=rows, statistics=stats,
        reload_max_absolute_errors=reload_errors))
    with (OUT / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = "# WISDOM: drei Seeds für LSTM und CfC\n\n"
    report += "Seeds 1, 2 und 3; 50×50-Eingaben, Mittelwert aller Zustände der zweiten Schicht, Adam 0,0003. "
    report += "Datenaufteilung bleibt fest: 12.285 Trainings-, 1.365 Validierungs- und 1.517 Testfenster. Seed 1 aus vorhandenen abgeschlossenen Läufen übernommen.\n\n"
    report += "| Modell | Test-Accuracy: Mittel ± SD | Macro-F1: Mittel ± SD |\n|---|---:|---:|\n"
    for model, values in stats.items():
        report += f"| {model.upper()} | {100 * values['accuracy']['mean']:.2f} ± {100 * values['accuracy']['sample_std']:.2f} % | {100 * values['macro_f1']['mean']:.2f} ± {100 * values['macro_f1']['sample_std']:.2f} % |\n"
    report += "\nSD ist die Stichprobenstandardabweichung über Trainings-Seeds, kein Konfidenzintervall.\n\n"
    report += "| Modell | Seed | Test-Accuracy | Macro-F1 | Epochen | Ausgewertete Epoche |\n|---|---:|---:|---:|---:|---:|\n"
    for r in rows:
        report += f"| {r['model'].upper()} | {r['seed']} | {100 * r['accuracy']:.2f} % | {100 * r['macro_f1']:.2f} % | {r['epochs']} | {r['evaluated_epoch']} |\n"
    report += "\nArchitektur, Lernrate und EarlyStopping unverändert; Seed variiert Initialisierung und Trainingsreihenfolge. "
    report += "CfC verwendet echte Paketabstände in Sekunden, ohne zusätzliche Zeitskalierung. "
    report += "Alle vorab festgelegten Seeds ausgewertet, keine Auswahl des besten Seeds. "
    report += "Prüfung von Daten, Konfiguration, Vorhersagen, unterschiedlichen Initialisierungen und Modell-Reload erfolgreich. "
    report += "Drei Seeds messen nur Trainingsstreuung auf derselben Aufteilung; Fenster derselben Aufnahmen liegen in mehreren Splits.\n"
    (OUT / "RESULTS.md").write_text(report)


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / "status.json").exists():
        raise RuntimeError("Queue already started; refusing overwrite")
    for model in ["lstm", "cfc"]:
        assert json.loads((RUNS / folder(model, 1) / "status.json").read_text())["stage"] == "completed"
    for seed in [2, 3]:
        for model in ["lstm", "cfc"]:
            run = RUNS / folder(model, seed)
            if run.exists() and any(run.iterdir()):
                raise RuntimeError("Run already exists: " + str(run))
    save(OUT / "protocol.json", dict(seeds=[1, 2, 3], new_seeds=[2, 3], learning_rate=0.0003,
        readout="mean", input_shape=[50, 50], fixed_data_split=True, time_unit="seconds", queue_order=["lstm2", "cfc2", "lstm3", "cfc3"],
        batch_size=8, max_epochs=100, early_stopping="Original val_loss, min_delta .0001, patience 10, start_from_epoch 5",
        created_at_utc=datetime.now(timezone.utc).isoformat()))
    completed = []
    for seed in [2, 3]:
        for model in ["lstm", "cfc"]:
            run = RUNS / folder(model, seed)
            run.mkdir(exist_ok=True)
            for name in ["run_wisdom_original.py", "wisdom_cfc_tf.py", "prepare_wisdom_cfc_reference.py", "run_wisdom_multiseed.py"]:
                shutil.copy2(ROOT / "scripts" / name, run / name.replace(".py", "_snapshot.py"))
            for name in ["environment.txt", "environment.json"]:
                shutil.copy2(RUNS / folder(model, 1) / name, run / name)
            cmd = [sys.executable, "-u", "scripts/run_wisdom_original.py", "train", "--variant", "original_50x50",
                "--temporal", model, "--readout", "mean", "--learning-rate", "0.0003", "--seed", str(seed), "--run-dir", str(run)]
            with (run / "train.log").open("w") as log:
                process = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                save(run / "launch.json", dict(pid=process.pid, command=cmd, started_at_utc=datetime.now(timezone.utc).isoformat()))
                save(OUT / "status.json", dict(stage="training", pid=os.getpid(), training_pid=process.pid, current_model=model, seed=seed, completed=completed))
                code = process.wait()
            completed.append(dict(model=model, seed=seed, returncode=code))
            print(json.dumps(completed[-1]), flush=True)
    if any(r["returncode"] != 0 for r in completed):
        raise RuntimeError("At least one training failed: " + json.dumps(completed))
    save(OUT / "status.json", dict(stage="verifying", pid=os.getpid(), completed=completed))
    summarize()
    save(OUT / "status.json", dict(stage="completed", pid=os.getpid(), completed=completed, report=str(OUT / "RESULTS.md")))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        OUT.mkdir(exist_ok=True)
        status = json.loads((OUT / "status.json").read_text()) if (OUT / "status.json").exists() else {}
        if status.get("pid") in (None, os.getpid()):
            save(OUT / "status.json", dict(status, stage="failed", pid=os.getpid(), error=repr(exc)))
        raise
