"""Fixed overnight training, validation ablations, and packet-loss diagnostics."""
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys

from wisdom_overnight_common import DATA, OUT, ROOT, RUNS, dense_folder, liquid_folder, plan, save

LABELS = {"lstm": "LSTM", "cfc": "CfC", "cfc_ncp": "CfC-NCP", "ltc": "LTC"}


def verify_job(job):
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
    run = RUNS / job["folder"]
    config = json.loads((run / "config.json").read_text())
    baseline = json.loads((RUNS / dense_folder("cfc", 1) / "config.json").read_text())
    assert config["seed"] == job["seed"] and config["input_shape"] == [50, 50]
    assert config["prepared_manifest_sha256"] == baseline["prepared_manifest_sha256"]
    assert config[job["model"]]["readout"] == "mean"
    assert config["batch_size"] == 8 and config["max_epochs"] == 100
    assert config["optimizer"] == baseline["optimizer"]
    if job["model"] != "lstm":
        assert config["time_input"]["mode"] == job["time_mode"]
        assert config["time_input"]["scale"] == job["time_scale"]
        assert json.loads((run / "cell_parity.json").read_text())["passed"]
        times = np.load(DATA / "train_provenance.npz")["local_timestamp_us"]
        assert config["time_input"]["training_mean_seconds"] == float((np.diff(times, axis=1) / 1e6).mean())
    split = "validation" if job["validation_only"] else "test"
    assert config["evaluation_split"] == split
    if job["validation_only"]:
        assert not (run / "test_predictions.npz").exists()
    metrics = json.loads((run / "metrics.json").read_text())
    truth = np.load(DATA / f"{split}_y.npy").argmax(axis=1)
    with np.load(run / f"{split}_predictions.npz") as predictions:
        assert np.array_equal(predictions["truth"], truth)
        assert np.isfinite(predictions["probabilities"]).all()
        assert np.allclose(predictions["probabilities"].sum(axis=1), 1, atol=1e-5)
        assert np.array_equal(predictions["predicted"], predictions["probabilities"].argmax(axis=1))
        accuracy = float(accuracy_score(truth, predictions["predicted"]))
        macro = float(f1_score(truth, predictions["predicted"], average="macro"))
        assert np.isclose(accuracy, metrics[f"{split}_accuracy_sample_weighted"])
        assert np.isclose(macro, metrics[f"{split}_macro_f1"])
        assert np.array_equal(confusion_matrix(truth, predictions["predicted"], labels=list(range(6))), metrics["confusion_matrix"])
    save(run / "overnight_verification.json", dict(passed=True, split=split, windows=len(truth), accuracy=accuracy, macro_f1=macro))


def report(completed):
    import numpy as np
    rows = []
    clean_path = OUT / "packet_loss/results.json"
    clean = {}
    if clean_path.exists():
        clean = {r["folder"]: r for r in json.loads(clean_path.read_text())["rows"] if r["pattern"] == "none"}
    def validation_row(folder, model, seed, group, condition):
        run = RUNS / folder
        if not (run / "metrics.json").exists():
            return
        metrics = json.loads((run / "metrics.json").read_text())
        split = metrics.get("evaluation_split", "test")
        if folder in clean:
            accuracy, f1 = clean[folder]["accuracy"], clean[folder]["macro_f1"]
        elif split == "validation":
            accuracy, f1 = metrics["validation_accuracy_sample_weighted"], metrics["validation_macro_f1"]
        else:
            history = list(csv.DictReader((run / "history.csv").open()))
            epoch = metrics["early_stopping_best_epoch"] if metrics["weights_match_early_stopping_best"] else metrics["epochs"]
            accuracy, f1 = float(history[epoch - 1]["val_accuracy"]), None
        cfg = json.loads((run / "config.json").read_text())
        rows.append(dict(group=group, condition=condition, model=model, seed=seed, split="validation", accuracy=accuracy, macro_f1=f1,
            epochs=metrics["epochs"], evaluated_epoch=metrics["early_stopping_best_epoch"] if metrics["weights_match_early_stopping_best"] else metrics["epochs"], parameters=cfg["parameters"]))
    for model in ["lstm", "cfc"]:
        for seed in range(1, 6):
            run = RUNS / dense_folder(model, seed)
            if not (run / "metrics.json").exists():
                continue
            metrics = json.loads((run / "metrics.json").read_text())
            cfg = json.loads((run / "config.json").read_text())
            rows.append(dict(group="five_seeds", condition="measured_seconds", model=model, seed=seed,
                split="test", accuracy=metrics["test_accuracy_sample_weighted"], macro_f1=metrics["test_macro_f1"], epochs=metrics["epochs"],
                evaluated_epoch=metrics["early_stopping_best_epoch"] if metrics["weights_match_early_stopping_best"] else metrics["epochs"], parameters=cfg["parameters"]))
            if seed <= 3:
                validation_row(run.name, model, seed, "four_models", "measured_seconds")
                if model == "cfc":
                    validation_row(run.name, model, seed, "time_ablation", "measured_seconds")
    for job in plan():
        if job["group"] == "seed_extension":
            continue
        run = RUNS / job["folder"]
        if (run / "overnight_verification.json").exists():
            validation_row(job["folder"], job["model"], job["seed"],
                "four_models" if job["group"] == "liquid_comparison" else "time_ablation",
                job["time_mode"] + "_" + job["time_scale"])
    aggregates = []
    for group, model, condition in sorted(set((r["group"], r["model"], r["condition"]) for r in rows)):
        selected = [r for r in rows if (r["group"], r["model"], r["condition"]) == (group, model, condition)]
        stats = {}
        for key in ["accuracy", "macro_f1"]:
            values = [r[key] for r in selected]
            stats[key] = None if any(v is None for v in values) else dict(mean=float(np.mean(values)),
                std=float(np.std(values, ddof=1)) if len(values) > 1 else None)
        aggregates.append(dict(group=group, model=model, condition=condition, n=len(selected), split=selected[0]["split"], statistics=stats))
    save(OUT / "comparison.json", dict(rows=rows, aggregates=aggregates, completed=completed,
        note="SD across fixed training seeds; validation rows marked separately from test rows"))
    if rows:
        with (OUT / "comparison.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    text = "# WISDOM: Nachtpaket auf50×50\n\n"
    text += f"Abgeschlossene neue Trainingsläufe: {len(completed)}/{len(plan())}. Status: [status.json](status.json).\n\n"
    text += "Alle Modelle mit Mittelwertbildung, Adam0,0003, Batch8 und ursprünglichem EarlyStopping. "
    text += "Zeitvergleich und neue CfC-NCP/LTC-Varianten ausschließlich auf Validierung; nur die vorab festgelegte Seed-Erweiterung ergänzt Testwerte.\n\n"
    names = {"five_seeds": "LSTM/CfC: Testwerte über fünf Seeds", "four_models": "Vier Modellfamilien: Validierung über drei Seeds", "time_ablation": "CfC-Zeitvergleich: Validierung über drei Seeds"}
    def number(stat):
        if stat is None:
            return "—"
        sd = f" ± {100 * stat['std']:.2f}" if stat["std"] is not None else ""
        return f"{100 * stat['mean']:.2f}{sd} %"
    for group, title in names.items():
        text += "## " + title + "\n\n| Modell | Zeitbedingung | Seeds | Accuracy ± SD | Macro-F1 ± SD |\n|---|---|---:|---:|---:|\n"
        for row in aggregates:
            if row["group"] == group:
                text += f"| {LABELS[row['model']]} | {row['condition']} | {row['n']} | {number(row['statistics']['accuracy'])} | {number(row['statistics']['macro_f1'])} |\n"
        text += "\n"
    text += "Vor Ende der Reload-Prüfung können Validierungs-Accuracy-Werte aus der passenden History-Epoche stammen; Macro-F1 wird dann nicht geschätzt. "
    text += "Nach Abschluss stammen saubere Validierungswerte aus der Inferenz neu geladener Modelle. "
    text += "SD ist die Stichprobenstandardabweichung (ddof1), kein Konfidenzintervall. "
    text += "CfC-NCP hat70 Neuronen mit sechs Motor-Ausgängen; Mittelung der Logits vor Softmax. LTC hat70→35 Zustände und sechs ODE-Unterschritte. "
    text += "Wiring-Seed des NCP bleibt22222; Trainings-Seeds variieren die Gewichte. Keine Parameterbudget-Angleichung. "
    text += "Zeitnormierung verwendet ausschließlich den mittleren Trainingsabstand.\n\n"
    text += "[Paketverlust-Auswertung](packet_loss/RESULTS.md) · [Protokoll](protocol.json) · [Einzelergebnisse](comparison.csv).\n\n"
    text += "Feste Datenaufteilung mit Aufnahmen in mehreren Splits; keine Generalisierungsaussage zu unbekannten Personen. "
    text += "Frühere Testvergleiche bleiben explorativ. Alle festgelegten Seeds werden berichtet, keine Auswahl des besten Seeds.\n"
    failures = [r for r in completed if not r.get("verified")]
    if failures:
        text += "\nFehlgeschlagene Trainings-/Prüfschritte: " + json.dumps(failures) + "\n"
    (OUT / "RESULTS.md").write_text(text)


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / "status.json").exists():
        raise RuntimeError("Night queue already started")
    jobs = plan()
    for job in jobs:
        run = RUNS / job["folder"]
        if run.exists() and any(run.iterdir()):
            raise RuntimeError("Refusing to overwrite " + str(run))
    source_files = ["run_wisdom_original.py", "wisdom_cfc_tf.py", "wisdom_liquid_tf.py", "wisdom_overnight_common.py", "run_wisdom_overnight.py", "evaluate_wisdom_overnight_loss.py"]
    save(OUT / "protocol.json", dict(jobs=jobs, training_runs=len(jobs), learning_rate=0.0003, readout="mean",
        input_shape=[50, 50], batch_size=8, max_epochs=100, time_units="seconds unless predeclared train_mean time ablation",
        source_sha256={name: hashlib.sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() for name in source_files},
        created_at_utc=datetime.now(timezone.utc).isoformat(), loss_rates=[.1, .3, .5, .7], loss_mask_seeds=[101, 102, 103],
        loss_training_seeds=[1, 2, 3], endpoints_retained=True, loss_scope="validation only"))
    completed = []
    for index, job in enumerate(jobs):
        run = RUNS / job["folder"]
        run.mkdir(exist_ok=True)
        for name in source_files:
            shutil.copy2(ROOT / "scripts" / name, run / name.replace(".py", "_snapshot.py"))
        baseline = RUNS / dense_folder("lstm" if job["model"] == "lstm" else "cfc", 1)
        for name in ["environment.txt", "environment.json"]:
            shutil.copy2(baseline / name, run / name)
        cmd = [sys.executable, "-u", "scripts/run_wisdom_original.py", "train", "--variant", "original_50x50",
            "--temporal", job["model"], "--readout", "mean", "--learning-rate", "0.0003", "--seed", str(job["seed"]),
            "--time-mode", job["time_mode"], "--time-scale", job["time_scale"], "--run-dir", str(run)]
        if job["validation_only"]:
            cmd.append("--validation-only")
        with (run / "train.log").open("w") as log:
            process = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            save(run / "launch.json", dict(pid=process.pid, command=cmd, started_at_utc=datetime.now(timezone.utc).isoformat()))
            save(OUT / "status.json", dict(stage="training", pid=os.getpid(), training_pid=process.pid,
                current_job=job, job_index=index + 1, training_jobs=len(jobs), completed=completed))
            code = process.wait()
        item = dict(folder=job["folder"], model=job["model"], seed=job["seed"], returncode=code, verified=False)
        try:
            if code != 0:
                raise RuntimeError("Training exited with code " + str(code))
            verify_job(job)
            item["verified"] = True
        except Exception as exc:
            item["error"] = repr(exc)
        completed.append(item)
        print(json.dumps(item), flush=True)
        report(completed)
    save(OUT / "status.json", dict(stage="validation_reload_and_packet_loss", pid=os.getpid(), completed=completed))
    with (OUT / "packet_loss.log").open("w") as log:
        process = subprocess.Popen([sys.executable, "-u", "scripts/evaluate_wisdom_overnight_loss.py"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        save(OUT / "status.json", dict(stage="validation_reload_and_packet_loss", pid=os.getpid(), evaluation_pid=process.pid, completed=completed))
        code = process.wait()
    loss_status = json.loads((OUT / "packet_loss/status.json").read_text()) if (OUT / "packet_loss/status.json").exists() else {}
    report(completed)
    success = all(item["verified"] for item in completed) and code == 0 and loss_status.get("stage") == "completed"
    save(OUT / "status.json", dict(stage="completed" if success else "completed_with_errors", pid=os.getpid(), completed=completed,
        evaluation_returncode=code, packet_loss_status=loss_status, report=str(OUT / "RESULTS.md")))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        OUT.mkdir(exist_ok=True)
        status = json.loads((OUT / "status.json").read_text()) if (OUT / "status.json").exists() else {}
        if status.get("pid") in (None, os.getpid()):
            save(OUT / "status.json", dict(status, stage="failed", pid=os.getpid(), error=repr(exc)))
        raise
