"""Validation-only loss experiments with real removal and shared packet masks."""
import csv
import hashlib
import json
import os
from pathlib import Path
import time

from wisdom_overnight_common import DATA, OUT, RUNS, MODEL_NAMES, evaluation_models, inputs_for, save


def retained_indices(windows, length, rate, pattern, mask_seed):
    """Keep both endpoints so every corruption retains the same time span."""
    import numpy as np
    drop = int(round(length * rate))
    if not 0 <= drop <= length - 2:
        raise ValueError("Loss rate must leave both endpoints")
    if pattern not in ("iid", "block"):
        raise ValueError(pattern)
    rng = np.random.default_rng(mask_seed + 10000 * (pattern == "block") + 101 * drop)
    result = []
    for _ in range(windows):
        if drop == 0:
            deleted = np.array([], dtype=int)
        elif pattern == "iid":
            deleted = rng.choice(np.arange(1, length - 1), size=drop, replace=False)
        else:
            begin = int(rng.integers(1, length - drop))
            deleted = np.arange(begin, begin + drop)
        result.append(np.setdiff1d(np.arange(length), deleted))
    indices = np.asarray(result, dtype=np.int64)
    assert indices.shape == (windows, length - drop)
    assert (indices[:, 0] == 0).all() and (indices[:, -1] == length - 1).all()
    assert (np.diff(indices, axis=1) > 0).all()
    return indices


def dynamic_model(model, seed, weights):
    from run_wisdom_original import build_mean_lstm
    from wisdom_cfc_tf import build_model as cfc
    from wisdom_liquid_tf import build_model as liquid
    from wisdom_overnight_common import ROOT
    if model == "lstm":
        result = build_mean_lstm((None, 50))
    elif model == "cfc":
        result = cfc((None, 50), ROOT / f"results/wisdom/cfc_setup_50x50/torch_reference_seed{seed}.npz", readout="mean")
    else:
        prefix = "ncp" if model == "cfc_ncp" else "ltc"
        result = liquid((None, 50), ROOT / f"results/wisdom/liquid_setup_50x50/{prefix}_reference_seed{seed}.npz", model, readout="mean")
    result.set_weights(weights)
    # Sequence lengths vary; use ordinary graph prediction to avoid repeated XLA builds.
    result.compile(optimizer="adam", loss="categorical_crossentropy", jit_compile=False)
    return result


def summarize(rows, errors):
    import numpy as np
    robust = OUT / "packet_loss"
    save(robust / "results.json", dict(scope="validation only", rows=rows, errors=errors,
        mask_seeds=[101, 102, 103], training_seeds=[1, 2, 3], endpoints_retained=True))
    if rows:
        with (robust / "results.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    aggregate = []
    keys = sorted(set((r["model"], r["pattern"], r["loss_rate"]) for r in rows if r["loss_eligible"]))
    for model, pattern, rate in keys:
        selected = [r for r in rows if r["model"] == model and r["pattern"] == pattern and r["loss_rate"] == rate and r["loss_eligible"]]
        per_seed = []
        for seed in sorted(set(r["seed"] for r in selected)):
            group = [r for r in selected if r["seed"] == seed]
            per_seed.append(dict(seed=seed, accuracy=float(np.mean([r["accuracy"] for r in group])), macro_f1=float(np.mean([r["macro_f1"] for r in group]))))
        aggregate.append(dict(model=model, pattern=pattern, loss_rate=rate, training_seeds=len(per_seed),
            accuracy_mean=float(np.mean([r["accuracy"] for r in per_seed])),
            accuracy_std=float(np.std([r["accuracy"] for r in per_seed], ddof=1)) if len(per_seed) > 1 else None,
            macro_f1_mean=float(np.mean([r["macro_f1"] for r in per_seed])),
            per_training_seed=per_seed))
    save(robust / "aggregate.json", dict(rows=aggregate, errors=errors,
        standard_deviation="Across training seeds after averaging mask replicates within each seed; ddof=1"))
    report = "# WISDOM: Paketverluste auf Validierungsfenstern\n\n"
    report += "Echte Paketentfernung, gleiche gespeicherte Masken für alle Modelle, keine Auffüllung. "
    report += "Erstes und letztes Paket bleiben erhalten; 10/30/50/70 % aller50 Pakete werden im Inneren entfernt. "
    report += "IID bedeutet zufällig gewählte Positionen bei exakt festgelegter Verlustzahl; Block bedeutet eine zusammenhängende Lücke. "
    report += "Trainings-Seeds1–3, Masken-Seeds101–103; Mittelwertbildung nur über verbleibende Zustände. "
    report += "Δt wird aus den Zeitstempeln der verbleibenden Pakete neu berechnet, erster Abstand null. "
    report += "SD über Trainings-Seeds nach Mittelung der Maskenwiederholungen; kein Konfidenzintervall.\n\n"
    report += "| Modell | Verlustmuster | Verlust | Seeds | Validierungs-Accuracy | Macro-F1 |\n|---|---|---:|---:|---:|---:|\n"
    for r in aggregate:
        sd = f" ± {100 * r['accuracy_std']:.2f}" if r["accuracy_std"] is not None else ""
        report += f"| {r['model']} | {r['pattern']} | {100 * r['loss_rate']:.0f} % | {r['training_seeds']} | {100 * r['accuracy_mean']:.2f}{sd} % | {100 * r['macro_f1_mean']:.2f} % |\n"
    report += "\nDies ist eine Robustheitsdiagnose auf bekanntem Validierungsbestand, kein Beleg für reale Funkpaketverluste oder Generalisierung auf neue Personen.\n"
    if errors:
        report += "\nFehlgeschlagene Modellprüfungen: " + json.dumps(errors) + "\n"
    (robust / "RESULTS.md").write_text(report)


def main():
    import numpy as np
    import tensorflow as tf
    import wisdom_cfc_tf, wisdom_liquid_tf  # SavedModel registration.
    from sklearn.metrics import accuracy_score, f1_score
    robust = OUT / "packet_loss"
    robust.mkdir(exist_ok=True)
    if (robust / "status.json").exists():
        raise RuntimeError("Loss evaluation already started")
    for device in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(device, True)
    tf.config.experimental.enable_tensor_float_32_execution(False)
    x = np.load(DATA / "validation_x.npy")
    truth = np.load(DATA / "validation_y.npy").argmax(axis=1)
    times = np.load(DATA / "validation_provenance.npz")["local_timestamp_us"]
    cases = []
    for pattern in ["iid", "block"]:
        for rate in [.1, .3, .5, .7]:
            for mask_seed in [101, 102, 103]:
                indices = retained_indices(len(x), 50, rate, pattern, mask_seed)
                case_id = f"{pattern}_{int(rate * 100)}_mask{mask_seed}"
                target = robust / "masks" / f"{case_id}.npz"
                target.parent.mkdir(exist_ok=True)
                np.savez_compressed(target, retained_indices=indices)
                cases.append((case_id, pattern, rate, mask_seed, indices))
    save(robust / "mask_manifest.json", {case_id: dict(sha256=hashlib.sha256((robust / "masks" / f"{case_id}.npz").read_bytes()).hexdigest(),
        pattern=pattern, loss_rate=rate, mask_seed=mask_seed) for case_id, pattern, rate, mask_seed, _ in cases})
    entries = evaluation_models()
    rows, errors = [], []
    for index, entry in enumerate(entries):
        name = entry["folder"]
        save(robust / "status.json", dict(stage="evaluating", model=name, model_index=index + 1, total_models=len(entries), completed_cases=len(rows), errors=errors))
        try:
            run = RUNS / name
            assert json.loads((run / "status.json").read_text())["stage"] == "completed"
            cfg = json.loads((run / "config.json").read_text())
            model = tf.keras.models.load_model(run / MODEL_NAMES[entry["model"]], compile=False)
            dynamic = dynamic_model(entry["model"], entry["seed"], model.get_weights())
            probe = inputs_for(cfg, x[:8], times[:8])
            error = float(np.max(np.abs(model(probe, training=False).numpy() - dynamic(probe, training=False).numpy())))
            assert error < 1e-4, (name, "dynamic model equivalence", error)
            selected_cases = [("clean", "none", 0.0, 0, None)] + (cases if entry["loss"] else [])
            for case_id, pattern, rate, mask_seed, indices in selected_cases:
                started = time.monotonic()
                if indices is None:
                    amplitudes, stamps = x, times
                else:
                    amplitudes = x[np.arange(len(x))[:, None], indices]
                    stamps = times[np.arange(len(times))[:, None], indices]
                    assert np.array_equal(stamps[:, -1] - stamps[:, 0], times[:, -1] - times[:, 0])
                probabilities = dynamic.predict(inputs_for(cfg, amplitudes, stamps), batch_size=128, verbose=0)
                assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)
                predicted = probabilities.argmax(axis=1)
                if indices is None and (run / "validation_predictions.npz").exists():
                    with np.load(run / "validation_predictions.npz") as original:
                        assert np.array_equal(original["truth"], truth)
                        reload_error = float(np.max(np.abs(original["probabilities"] - probabilities)))
                        assert reload_error < 1e-4, (name, "saved validation prediction mismatch", reload_error)
                destination = robust / "predictions" / name
                destination.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(destination / f"{case_id}.npz", probabilities=probabilities, truth=truth, predicted=predicted)
                rows.append(dict(model=entry["model"], seed=entry["seed"], folder=name, pattern=pattern,
                    loss_rate=rate, mask_seed=mask_seed, loss_eligible=entry["loss"], retained_packets=int(amplitudes.shape[1]),
                    accuracy=float(accuracy_score(truth, predicted)), macro_f1=float(f1_score(truth, predicted, average="macro")),
                    seconds=time.monotonic() - started, dynamic_reload_max_error=error))
                save(robust / "status.json", dict(stage="evaluating", model=name, case=case_id, model_index=index + 1,
                    total_models=len(entries), completed_cases=len(rows), errors=errors))
        except Exception as exc:
            errors.append(dict(folder=name, error=repr(exc)))
            print(name, repr(exc), flush=True)
        finally:
            tf.keras.backend.clear_session()
        summarize(rows, errors)
    save(robust / "status.json", dict(stage="completed_with_errors" if errors else "completed", completed_cases=len(rows), errors=errors))


if __name__ == "__main__":
    main()
