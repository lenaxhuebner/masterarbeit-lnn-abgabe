"""Six paired loss-augmented runs, followed by frozen-model loss evaluation."""
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys

from wisdom_loss_augmentation import OUT, ROOT, RUNS, DATA, RATES, folder
from wisdom_overnight_common import save


def verify_run(mode, seed):
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score
    run = RUNS / folder(mode, seed)
    cfg = json.loads((run / "config.json").read_text())
    metrics = json.loads((run / "metrics.json").read_text())
    assert cfg["seed"] == seed and cfg["time_input"]["mode"] == mode
    assert cfg["augmentation"]["rates"] == RATES and not cfg["augmentation"]["padding"]
    assert cfg["validation"]["windows_per_rate"] == [273] * 5
    assert metrics["scope"] == "validation only" and metrics["weights_match_early_stopping_best"]
    assert (run / "cfc_70_35/saved_model.pb").exists()
    assert not (run / "test_predictions.npz").exists()
    assert json.loads((run / "cell_parity.json").read_text())["passed"]
    history = list(csv.DictReader((run / "history.csv").open()))
    assert np.isclose(metrics["mixed_validation"]["crossentropy"], float(history[metrics["evaluated_epoch"] - 1]["val_loss"]), atol=1e-4, rtol=1e-4)
    for split in ["mixed_validation", "clean_validation"]:
        with np.load(run / f"{split}_predictions.npz") as p:
            assert p["probabilities"].shape == (1365, 6)
            assert np.isfinite(p["probabilities"]).all() and np.allclose(p["probabilities"].sum(axis=1), 1, atol=1e-5)
            assert np.array_equal(p["predicted"], p["probabilities"].argmax(axis=1))
            assert np.isclose(accuracy_score(p["truth"], p["predicted"]), metrics[split]["accuracy"])
            assert np.isclose(f1_score(p["truth"], p["predicted"], average="macro"), metrics[split]["macro_f1"])
    ledger = [json.loads(line) for line in (run / "augmentation_epochs.jsonl").read_text().splitlines()]
    assert len(ledger) >= metrics["epochs"]
    assert [r["epoch"] for r in ledger[:metrics["epochs"]]] == list(range(1, metrics["epochs"] + 1))
    assert all(r["windows"] == 12285 and sum(r["windows_by_loss_rate"].values()) == 12285 for r in ledger[:metrics["epochs"]])
    save(run / "verification.json", dict(passed=True, evaluation="validation only", completed_epochs=metrics["epochs"], evaluated_epoch=metrics["evaluated_epoch"]))


def verify_pair(seed):
    import numpy as np
    a, b = RUNS / folder("measured", seed), RUNS / folder("constant", seed)
    cfg_a, cfg_b = [json.loads((run / "config.json").read_text()) for run in [a, b]]
    for key in ["optimizer", "parameters", "seed", "prepared_manifest_sha256", "augmentation", "validation", "early_stopping", "cfc"]:
        assert cfg_a[key] == cfg_b[key], (seed, key)
    with np.load(a / "initial_weights.npz") as x, np.load(b / "initial_weights.npz") as y:
        assert set(x.files) == set(y.files) and all(np.array_equal(x[k], y[k]) for k in x.files)
    ledgers = [[json.loads(line) for line in (run / "augmentation_epochs.jsonl").read_text().splitlines()] for run in [a, b]]
    counts = [json.loads((run / "metrics.json").read_text())["epochs"] for run in [a, b]]
    paired_epochs = min(counts)
    assert ledgers[0][:paired_epochs] == ledgers[1][:paired_epochs]
    save(OUT / f"pair_verification_seed{seed}.json", dict(passed=True, same_initial_weights=True,
        identical_training_order_and_masks_through_epoch=paired_epochs, completed_epochs=counts,
        identical_fixed_validation_masks=True))


def training_report(completed):
    text = "# CfC mit Paketverlusten im Training\n\n"
    text += f"Neue Läufe abgeschlossen: {len(completed)}/6. Status und automatische Auswertung: [status.json](status.json).\n\n"
    text += "Echte gegen konstante Sekundenabstände, Seeds1–3. Gleiche Initialisierung und gepaarte Paketauswahl/Reihenfolge pro Seed. "
    text += "50-Paket-Ausgangsfenster mit0/10/30/50/70 % zufälligen oder zusammenhängenden Verlusten, ohne Auffüllen. "
    text += "CfC70→35, Mittelwert, Adam0,0003, Batch8, maximal100 Epochen. "
    text += "Modellwahl anhand einer festen gemischten Verlust-Validierung mit Masken-Seed202. Immer beste Gewichte wiederhergestellt, auch bei100 Epochen.\n\n"
    text += "| Zeitmodus | Seed | Epochen | Bestepoche | Gemischte Validierung | Vollständige Validierung |\n|---|---:|---:|---:|---:|---:|\n"
    for item in completed:
        run = RUNS / folder(item["mode"], item["seed"])
        if (run / "metrics.json").exists():
            m = json.loads((run / "metrics.json").read_text())
            text += f"| {item['mode']} | {item['seed']} | {m['epochs']} | {m['evaluated_epoch']} | {100 * m['mixed_validation']['accuracy']:.2f} % | {100 * m['clean_validation']['accuracy']:.2f} % |\n"
    text += "\n[Ausschließlich auf Validierung: Paketverlust-Auswertung](evaluation/RESULTS.md). "
    text += "Die bisherigen Modelle wurden auf sauberer Validierung ausgewählt, die neuen auf einer festgelegten Verlustmischung; "
    text += "ein Vergleich mit diesen Referenzen ändert auch das Auswahlkriterium. Primärvergleich ist die gepaarte neue Zeit-Ablation. Keine Testauswertung.\n"
    failures = [item for item in completed if not item["verified"]]
    if failures:
        text += "\nFehler: " + json.dumps(failures) + "\n"
    (OUT / "RESULTS.md").write_text(text)


def evaluate():
    import numpy as np
    import tensorflow as tf
    import wisdom_cfc_tf
    from sklearn.metrics import accuracy_score, f1_score
    from evaluate_wisdom_time_packet_loss import aggregate, time_inputs, SOURCE, POLICIES
    dest = OUT / "evaluation"
    dest.mkdir(exist_ok=True)
    for device in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(device, True)
    tf.config.experimental.enable_tensor_float_32_execution(False)
    x = np.load(DATA / "validation_x.npy")
    truth = np.load(DATA / "validation_y.npy").argmax(axis=1)
    times = np.load(DATA / "validation_provenance.npz")["local_timestamp_us"]
    manifest = json.loads((SOURCE / "mask_manifest.json").read_text())
    cases = [("clean", "none", 0.0, 0, np.broadcast_to(np.arange(50), (len(x), 50)))]
    for case_id, info in manifest.items():
        path = SOURCE / "masks" / f"{case_id}.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"]
        indices = np.load(path)["retained_indices"]
        assert indices.shape == (len(x), 50 - round(50 * info["loss_rate"]))
        assert (indices[:, 0] == 0).all() and (indices[:, -1] == 49).all()
        cases.append((case_id, info["pattern"], info["loss_rate"], info["mask_seed"], indices))
    assert len(cases) == 25
    rows = []
    for mode in ["measured", "constant"]:
        for seed in [1, 2, 3]:
            name = folder(mode, seed)
            run = RUNS / name
            cfg = json.loads((run / "config.json").read_text())
            model = tf.keras.models.load_model(run / "cfc_70_35", compile=False)
            model.compile(optimizer="adam", loss="categorical_crossentropy", jit_compile=False)
            for case_id, pattern, rate, mask_seed, indices in cases:
                amplitudes = x[np.arange(len(x))[:, None], indices]
                stamps = times[np.arange(len(x))[:, None], indices]
                supplied = [time_inputs(cfg, amplitudes, stamps, indices, policy, cfg["time_input"]["training_mean_seconds"]) for policy in POLICIES]
                combined = {key: np.concatenate([part[key] for part in supplied], axis=0) for key in supplied[0]}
                result = model.predict(combined, batch_size=128, verbose=0)
                measured_classes = result[:len(x)].argmax(axis=1)
                for i, policy in enumerate(POLICIES):
                    probabilities = result[i * len(x):(i + 1) * len(x)]
                    assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)
                    predicted = probabilities.argmax(axis=1)
                    if case_id == "clean" and policy == mode:
                        with np.load(run / "clean_validation_predictions.npz") as original:
                            assert np.array_equal(original["truth"], truth)
                            assert np.max(np.abs(probabilities - original["probabilities"])) < 1e-4
                    path = dest / "predictions" / name / policy
                    path.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(path / f"{case_id}.npz", probabilities=probabilities, truth=truth, predicted=predicted)
                    rows.append(dict(training_condition=mode + "_seconds", inference_policy=policy, seed=seed,
                        folder=name, pattern=pattern, loss_rate=rate, mask_seed=mask_seed,
                        accuracy=float(accuracy_score(truth, predicted)), macro_f1=float(f1_score(truth, predicted, average="macro")),
                        changed_fraction_vs_measured=float((predicted != measured_classes).mean())))
                save(dest / "status.json", dict(stage="evaluating", mode=mode, seed=seed, case=case_id, completed_cases=len(rows), total_cases=450))
            tf.keras.backend.clear_session()
            save(dest / "results.json", dict(scope="validation only", rows=rows))
    assert len(rows) == 450
    keys = [(r["training_condition"], r["inference_policy"], r["seed"], r["pattern"], r["loss_rate"], r["mask_seed"]) for r in rows]
    assert len(set(keys)) == 450
    agg = aggregate(rows)
    assert len(agg) == 54 and all(r["seeds"] == 3 for r in agg)
    save(dest / "aggregate.json", dict(rows=agg, standard_deviation="Across training seeds after averaging mask replicates, ddof=1"))
    with (dest / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    reference = json.loads((ROOT / "results/wisdom/time_packet_loss/aggregate.json").read_text())["rows"]
    def find(source, condition, policy, pattern, rate):
        return next(r for r in source if (r["training_condition"], r["inference_policy"], r["pattern"], r["loss_rate"]) == (condition, policy, pattern, rate))
    def cell(row):
        return f"{100 * row['accuracy_mean']:.2f} ± {100 * row['accuracy_std']:.2f} %"
    text = "# Zeitinformation nach Training mit Paketverlusten\n\n"
    text += "450 neue Inferenzfälle, sechs neue Modelle; Validierung ausschließlich auf denselben1.365 Fenstern. "
    text += "Trainings-Seeds1–3; Evaluationsmasken101–103 unverändert aus früheren Versuchen. "
    text += "Training mit frischen Verlustmasken je Epoche; separate feste Auswahlmasken202. Keine Testauswertung.\n\n"
    for pattern, title in [("iid", "Zufällige Verluste"), ("block", "Zusammenhängende Verluste")]:
        text += f"## {title}: ursprünglicher Zeitmodus des jeweiligen Modells\n\n| Training | Zeitmodus | 0 % | 10 % | 30 % | 50 % | 70 % |\n|---|---|---:|---:|---:|---:|---:|\n"
        for label, source in [("Vollständige Fenster", reference), ("Mit Verlusten", agg)]:
            for mode in ["measured", "constant"]:
                values = [find(source, mode + "_seconds", mode, "none", 0.0)] + [find(source, mode + "_seconds", mode, pattern, rate) for rate in [.1, .3, .5, .7]]
                text += f"| {label} | {mode} | " + " | ".join(cell(value) for value in values) + " |\n"
        text += "\n"
    text += "## Unveränderte Gewichte: mit echten Zeiten und Verlusten trainiert\n\n| Zeitangabe bei Vorhersage | Ohne Verlust | 70 % zufällig | 70 % Block |\n|---|---:|---:|---:|\n"
    for policy in POLICIES:
        values = [find(agg, "measured_seconds", policy, "none", 0.0), find(agg, "measured_seconds", policy, "iid", .7), find(agg, "measured_seconds", policy, "block", .7)]
        text += "| " + policy + " | " + " | ".join(cell(value) for value in values) + " |\n"
    text += "\nSD ist die Stichprobenstandardabweichung über Trainings-Seeds nach Mittelung der drei Maskenwiederholungen. "
    text += "gap_aware_nominal verwendet bekannte simulierte Paketpositionen, kein allgemein verfügbarer Fehlpaketzähler. "
    text += "Inferenz-Austausch kann Verteilungsverschiebungen verursachen. "
    text += "Die neuen Modelle wurden auf gemischtem Validierungsverlust ausgewählt, die alten Referenzen auf vollständigen Fenstern; der Referenzvergleich ändert deshalb auch das Auswahlkriterium. "
    text += "Der gepaarte neue Zeitvergleich hält Training, Initialisierung und Validierungsmasken sonst gleich. "
    text += "Fenster derselben Aufnahmen in mehreren Splits; keine Generalisierungsprüfung auf unbekannten Personen.\n"
    (dest / "RESULTS.md").write_text(text)
    save(dest / "status.json", dict(stage="completed", completed_cases=450, verified_unique_cases=True, report=str(dest / "RESULTS.md")))


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / "status.json").exists():
        raise RuntimeError("Loss-augmentation queue already started")
    assert json.loads((OUT / "preflight_inputs.json").read_text())["passed"]
    assert json.loads((OUT / "preflight_gpu.json").read_text())["passed"]
    jobs = [(seed, mode) for seed in [1, 2, 3] for mode in ["measured", "constant"]]
    for seed, mode in jobs:
        run = RUNS / folder(mode, seed)
        if run.exists() and any(run.iterdir()):
            raise RuntimeError("Refusing to overwrite " + str(run))
    save(OUT / "protocol.json", dict(jobs=[dict(seed=seed, mode=mode) for seed, mode in jobs], learning_rate=.0003,
        rates=RATES, input_shape=[50, 50], no_padding=True, batch_size=8, max_epochs=100,
        validation_mask_seed=202, evaluation_mask_seeds=[101, 102, 103], scope="validation only",
        checkpoint_selection="fixed mixed-loss validation crossentropy; always restore best weights",
        created_at_utc=datetime.now(timezone.utc).isoformat()))
    completed = []
    for index, (seed, mode) in enumerate(jobs):
        run = RUNS / folder(mode, seed)
        run.mkdir(exist_ok=True)
        for name in ["wisdom_loss_augmentation.py", "train_wisdom_loss_augmented.py", "run_wisdom_loss_augmented.py", "wisdom_cfc_tf.py"]:
            shutil.copy2(ROOT / "scripts" / name, run / name.replace(".py", "_snapshot.py"))
        baseline = RUNS / f"cfc_70_35_original50x50_mean_seconds_lr3e4_seed{seed}"
        for name in ["environment.txt", "environment.json"]:
            shutil.copy2(baseline / name, run / name)
        command = [sys.executable, "-u", "scripts/train_wisdom_loss_augmented.py", "--mode", mode, "--seed", str(seed)]
        with (run / "train.log").open("w") as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            save(run / "launch.json", dict(pid=process.pid, command=command, started_at_utc=datetime.now(timezone.utc).isoformat()))
            save(OUT / "status.json", dict(stage="training", pid=os.getpid(), training_pid=process.pid,
                mode=mode, seed=seed, job_index=index + 1, training_jobs=6, completed=completed))
            code = process.wait()
        item = dict(mode=mode, seed=seed, returncode=code, verified=False)
        try:
            if code != 0:
                raise RuntimeError("Training failed")
            verify_run(mode, seed)
            if mode == "constant":
                verify_pair(seed)
            item["verified"] = True
        except Exception as exc:
            item["error"] = repr(exc)
        completed.append(item)
        print(json.dumps(item), flush=True)
        training_report(completed)
    if not all(item["verified"] for item in completed):
        raise RuntimeError("At least one run or paired check failed; inspect completed list")
    save(OUT / "status.json", dict(stage="evaluating", pid=os.getpid(), completed=completed))
    evaluate()
    save(OUT / "status.json", dict(stage="completed", pid=os.getpid(), completed=completed, report=str(OUT / "RESULTS.md"), evaluation_report=str(OUT / "evaluation/RESULTS.md")))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        OUT.mkdir(exist_ok=True)
        status = json.loads((OUT / "status.json").read_text()) if (OUT / "status.json").exists() else {}
        if status.get("pid") in (None, os.getpid()):
            save(OUT / "status.json", dict(status, stage="failed", pid=os.getpid(), error=repr(exc)))
        raise
