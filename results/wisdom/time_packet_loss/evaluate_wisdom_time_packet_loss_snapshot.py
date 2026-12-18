"""Frozen CfC training-time and inference-time ablations under shared losses."""
import csv
import hashlib
import json
import os
from pathlib import Path
import time

from wisdom_overnight_common import ROOT, RUNS, DATA, dense_folder, inputs_for, save

OUT = ROOT / "results/wisdom/time_packet_loss"
SOURCE = ROOT / "results/wisdom/overnight_50x50/packet_loss"
CONDITIONS = ["measured_seconds", "constant_seconds", "measured_train_mean", "constant_train_mean"]
POLICIES = ["measured", "constant", "gap_aware_nominal"]


def folder(condition, seed):
    return dense_folder("cfc", seed) if condition == "measured_seconds" else f"night_cfc_time_{condition}_seed{seed}"


def time_inputs(config, amplitudes, timestamps, indices, policy, training_mean):
    import numpy as np
    cfg = dict(config)
    scale = cfg.get("time_input", {}).get("scale", "seconds")
    cfg["time_input"] = dict(mode="constant" if policy == "constant" else "measured", scale=scale, training_mean_seconds=training_mean)
    value = inputs_for(cfg, amplitudes, timestamps)
    if policy == "gap_aware_nominal":
        delta = np.zeros(indices.shape, dtype=np.float64)
        delta[:, 1:] = np.diff(indices, axis=1) * training_mean
        delta = delta.astype(np.float32)[..., None]
        if scale == "train_mean":
            delta /= training_mean
        value["delta_seconds"] = delta
    elif policy not in ("measured", "constant"):
        raise ValueError(policy)
    return value


def aggregate(rows):
    import numpy as np
    result = []
    keys = sorted(set((r["training_condition"], r["inference_policy"], r["pattern"], r["loss_rate"]) for r in rows))
    for condition, policy, pattern, rate in keys:
        selected = [r for r in rows if (r["training_condition"], r["inference_policy"], r["pattern"], r["loss_rate"]) == (condition, policy, pattern, rate)]
        per_seed = []
        for seed in sorted(set(r["seed"] for r in selected)):
            group = [r for r in selected if r["seed"] == seed]
            per_seed.append(dict(seed=seed, masks=len(group), accuracy=float(np.mean([r["accuracy"] for r in group])),
                macro_f1=float(np.mean([r["macro_f1"] for r in group])), changed_fraction=float(np.mean([r["changed_fraction_vs_measured"] for r in group]))))
        result.append(dict(training_condition=condition, inference_policy=policy, pattern=pattern, loss_rate=rate, seeds=len(per_seed),
            accuracy_mean=float(np.mean([r["accuracy"] for r in per_seed])),
            accuracy_std=float(np.std([r["accuracy"] for r in per_seed], ddof=1)) if len(per_seed) > 1 else None,
            macro_f1_mean=float(np.mean([r["macro_f1"] for r in per_seed])), per_seed=per_seed))
    return result


def report(rows):
    import numpy as np
    aggregates = aggregate(rows)
    save(OUT / "results.json", dict(scope="validation only", rows=rows))
    save(OUT / "aggregate.json", dict(rows=aggregates, standard_deviation="Across training seeds after averaging mask replicates within each seed, ddof=1"))
    if rows:
        with (OUT / "results.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    def find(condition, policy, pattern, rate):
        return next((r for r in aggregates if (r["training_condition"], r["inference_policy"], r["pattern"], r["loss_rate"]) == (condition, policy, pattern, rate)), None)
    def cell(row):
        if row is None:
            return "—"
        sd = f" ± {100 * row['accuracy_std']:.2f}" if row["accuracy_std"] is not None else ""
        return f"{100 * row['accuracy_mean']:.2f}{sd} % (n={row['seeds']})"
    text = "# CfC: Nutzen der Zeitinformation bei Paketverlusten\n\n"
    text += f"{len(rows)}/900 Fälle abgeschlossen. Alle Auswertungen auf denselben1.365 Validierungsfenstern; feste Gewichte, kein Training und keine Testauswertung.\n\n"
    text += "Vier bestehende Trainingsbedingungen, jeweils Seeds1–3. Pro Verlustfall identische gespeicherte Masken aus dem Nachtpaket, drei Masken-Seeds101–103. "
    text += "Zufällig gewählte Positionen bei fester Verlustanzahl (Dateikürzel iid) und zusammenhängende Lücken; Randpakete erhalten. "
    text += "Gemittelt wird nur über verbleibende Zustände. SD über Trainings-Seeds nach Mittelung der Maskenwiederholungen.\n\n"
    text += "## Vergleich der Trainingsbedingungen mit ihrer ursprünglichen Zeitübergabe\n\n"
    for pattern, title in [("iid", "Zufällige Verluste"), ("block", "Zusammenhängende Verluste")]:
        text += f"### {title}\n\n| Trainingsbedingung | 0 % | 10 % | 30 % | 50 % | 70 % |\n|---|---:|---:|---:|---:|---:|\n"
        for condition in CONDITIONS:
            native = "measured" if condition.startswith("measured") else "constant"
            values = [cell(find(condition, native, "none", 0.0))] + [cell(find(condition, native, pattern, rate)) for rate in [.1, .3, .5, .7]]
            text += "| " + condition + " | " + " | ".join(values) + " |\n"
        text += "\n"
    text += "## Austausch der Zeitangaben bei identischen Gewichten\n\n"
    for condition in ["measured_seconds", "measured_train_mean"]:
        text += f"### Trainiert mit {condition}\n\n| Zeitangabe bei Vorhersage | Ohne Verlust | 70 % zufällig | 70 % Block |\n|---|---:|---:|---:|\n"
        for policy in POLICIES:
            values = [cell(find(condition, policy, "none", 0.0)), cell(find(condition, policy, "iid", .7)), cell(find(condition, policy, "block", .7))]
            text += "| " + policy + " | " + " | ".join(values) + " |\n"
        text += "\n"
    paired = []
    for condition in ["measured_seconds", "measured_train_mean"]:
        for pattern in ["iid", "block"]:
            for rate in [.1, .3, .5, .7]:
                a, b = find(condition, "measured", pattern, rate), find(condition, "constant", pattern, rate)
                if a and b and a["seeds"] == b["seeds"] == 3:
                    delta = [x["accuracy"] - y["accuracy"] for x, y in zip(a["per_seed"], b["per_seed"])]
                    paired.append(dict(training_condition=condition, pattern=pattern, loss_rate=rate,
                        real_minus_constant_accuracy_pp=100 * float(np.mean(delta)), sample_std_pp=100 * float(np.std(delta, ddof=1))))
    save(OUT / "paired_inference_differences.json", paired)
    text += "measured: echte Zeitabstände verbleibender Pakete. constant: pro verbleibendem Schritt immer der mittlere Trainingsabstand, ohne Kompensation ausgefallener Pakete. "
    text += "gap_aware_nominal: mittlerer Trainingsabstand mal Abstand der bekannten ursprünglichen Paketindizes; berücksichtigt künstlich entfernte Pakete, aber keine ursprünglichen Zeitvariationen. "
    text += "Diese zusätzliche Kontrolle verwendet die in der Simulation bekannten Paketpositionen; sie ist kein Nachweis, dass diese Information im realen Betrieb ohne Zeitstempel vorläge. "
    text += "train_mean teilt die jeweils übergebenen Sekunden durch den ausschließlich im Training bestimmten Mittelwert. Erster Abstand bleibt null.\n\n"
    text += "Der Trainingsvergleich vergleicht unterschiedlich trainierte Modelle; der Austausch der Zeiteingabe untersucht dieselben Gewichte und kann eine Verteilungsverschiebung verursachen. "
    text += "Beide Ergebnisse sind getrennt zu interpretieren. Feste Fensteraufteilung mit Aufnahmen in mehreren Splits, explorative Robustheitsdiagnose. "
    text += "Referenzen aus dem Nachtpaket werden mit Prüfsummen und einem numerischen Reload-Abgleich wiederverwendet.\n"
    (OUT / "RESULTS.md").write_text(text)


def main():
    import numpy as np
    import tensorflow as tf
    import wisdom_cfc_tf
    from sklearn.metrics import accuracy_score, f1_score
    from evaluate_wisdom_overnight_loss import dynamic_model
    OUT.mkdir(exist_ok=True)
    if (OUT / "status.json").exists():
        raise RuntimeError("Evaluation already started")
    for device in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(device, True)
    tf.config.experimental.enable_tensor_float_32_execution(False)
    x = np.load(DATA / "validation_x.npy")
    truth = np.load(DATA / "validation_y.npy").argmax(axis=1)
    times = np.load(DATA / "validation_provenance.npz")["local_timestamp_us"]
    train_times = np.load(DATA / "train_provenance.npz")["local_timestamp_us"]
    training_mean = float((np.diff(train_times, axis=1) / 1e6).mean())
    manifest = json.loads((SOURCE / "mask_manifest.json").read_text())
    cases = [("clean", "none", 0.0, 0, np.broadcast_to(np.arange(50), (len(x), 50)))]
    for case_id, info in manifest.items():
        path = SOURCE / "masks" / f"{case_id}.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"]
        indices = np.load(path)["retained_indices"]
        assert indices.shape == (len(x), 50 - round(info["loss_rate"] * 50))
        assert (indices[:, 0] == 0).all() and (indices[:, -1] == 49).all() and (np.diff(indices, axis=1) > 0).all()
        cases.append((case_id, info["pattern"], info["loss_rate"], info["mask_seed"], indices))
    assert len(cases) == 25
    save(OUT / "protocol.json", dict(conditions=CONDITIONS, inference_policies=POLICIES, training_seeds=[1, 2, 3], mask_seeds=[101, 102, 103],
        cases=900, scope="validation only", training_mean_seconds=training_mean, first_delta=0.0,
        source_mask_manifest_sha256=hashlib.sha256((SOURCE / "mask_manifest.json").read_bytes()).hexdigest(), source_mask_manifest=manifest))
    rows, verification = [], {}
    for condition in CONDITIONS:
        for seed in [1, 2, 3]:
            name = folder(condition, seed)
            run = RUNS / name
            cfg = json.loads((run / "config.json").read_text())
            assert cfg["seed"] == seed and cfg["cfc"]["readout"] == "mean" and cfg["input_shape"] == [50, 50]
            baseline = json.loads((RUNS / dense_folder("cfc", seed) / "config.json").read_text())
            assert cfg["prepared_manifest_sha256"] == baseline["prepared_manifest_sha256"]
            assert cfg["optimizer"] == baseline["optimizer"] and cfg["parameters"] == baseline["parameters"]
            assert cfg["cfc"]["torch_reference_sha256"] == baseline["cfc"]["torch_reference_sha256"]
            assert json.loads((run / "status.json").read_text())["stage"] == "completed"
            expected_policy = "measured" if condition.startswith("measured") else "constant"
            expected_scale = "train_mean" if condition.endswith("train_mean") else "seconds"
            policy = cfg.get("time_input", dict(mode="measured", scale="seconds"))
            assert policy["mode"] == expected_policy and policy["scale"] == expected_scale
            if "training_mean_seconds" in policy:
                assert policy["training_mean_seconds"] == training_mean
            frozen = tf.keras.models.load_model(run / "cfc_70_35", compile=False)
            model = dynamic_model("cfc", seed, frozen.get_weights())
            probe_indices = np.broadcast_to(np.arange(50), (8, 50))
            probe = time_inputs(cfg, x[:8], times[:8], probe_indices, expected_policy, training_mean)
            reload_error = float(np.max(np.abs(frozen(probe, training=False).numpy() - model(probe, training=False).numpy())))
            assert reload_error < 1e-4
            verification[name] = dict(reload_max_error=reload_error, config_sha256=hashlib.sha256((run / "config.json").read_bytes()).hexdigest(), cached_cases=[])
            for case_id, pattern, rate, mask_seed, indices in cases:
                started = time.monotonic()
                amplitudes = x[np.arange(len(x))[:, None], indices]
                stamps = times[np.arange(len(x))[:, None], indices]
                probability_by_policy = {}
                cache = SOURCE / "predictions" / name / f"{case_id}.npz"
                if cache.exists():
                    with np.load(cache) as p:
                        assert np.array_equal(p["truth"], truth)
                        probability_by_policy[expected_policy] = p["probabilities"].copy()
                    if case_id == "clean":
                        actual = model(time_inputs(cfg, x[:8], times[:8], probe_indices, expected_policy, training_mean), training=False).numpy()
                        assert np.max(np.abs(actual - probability_by_policy[expected_policy][:8])) < 1e-4
                    verification[name]["cached_cases"].append(dict(case=case_id, sha256=hashlib.sha256(cache.read_bytes()).hexdigest()))
                pending = [policy for policy in POLICIES if policy not in probability_by_policy]
                supplied = [time_inputs(cfg, amplitudes, stamps, indices, policy, training_mean) for policy in pending]
                combined = {key: np.concatenate([value[key] for value in supplied], axis=0) for key in supplied[0]}
                result = model.predict(combined, batch_size=128, verbose=0)
                for i, policy in enumerate(pending):
                    probability_by_policy[policy] = result[i * len(x):(i + 1) * len(x)]
                measured_classes = probability_by_policy["measured"].argmax(axis=1)
                for infer_policy in POLICIES:
                    probabilities = probability_by_policy[infer_policy]
                    assert probabilities.shape == (len(x), 6) and np.isfinite(probabilities).all()
                    assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)
                    predicted = probabilities.argmax(axis=1)
                    destination = OUT / "predictions" / name / infer_policy
                    destination.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(destination / f"{case_id}.npz", probabilities=probabilities, truth=truth, predicted=predicted)
                    rows.append(dict(training_condition=condition, inference_policy=infer_policy, seed=seed, folder=name, pattern=pattern, loss_rate=rate,
                        mask_seed=mask_seed, retained_packets=int(indices.shape[1]), accuracy=float(accuracy_score(truth, predicted)),
                        macro_f1=float(f1_score(truth, predicted, average="macro")), changed_fraction_vs_measured=float((predicted != measured_classes).mean()),
                        mean_absolute_probability_change_vs_measured=float(np.abs(probabilities - probability_by_policy["measured"]).mean()),
                        cached_native=bool(infer_policy == expected_policy and cache.exists())))
                save(OUT / "status.json", dict(stage="evaluating", pid=os.getpid(), condition=condition, seed=seed, case=case_id, completed_cases=len(rows), total_cases=900,
                    last_case_seconds=time.monotonic() - started))
            tf.keras.backend.clear_session()
            report(rows)
            save(OUT / "verification.json", dict(passed=True, completed_models=len(verification), models=verification))
    assert len(rows) == 900
    save(OUT / "status.json", dict(stage="completed", pid=os.getpid(), completed_cases=len(rows), total_cases=900, report=str(OUT / "RESULTS.md")))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        OUT.mkdir(exist_ok=True)
        previous = json.loads((OUT / "status.json").read_text()) if (OUT / "status.json").exists() else {}
        if previous.get("pid") in (None, os.getpid()):
            save(OUT / "status.json", dict(previous, stage="failed", pid=os.getpid(), error=repr(exc)))
        raise
