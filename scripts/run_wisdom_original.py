"""Prepare and train WISDOM har_rnn_70_35, original or paper input shape.

Use the TensorFlow Python environment recorded in results/wisdom/README.md.
Original model, data loader, preprocessing and early stopping are reused.
"""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/dataset_search/after_wimans/round3/WISDOM"
DATA = ROOT / "data/processed/wisdom/original_code_50x50"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def original_module():
    sys.path.insert(0, str(SOURCE / "scripts/data_related"))
    path = SOURCE / "scripts/train_models/train_rnn_models.py"
    spec = importlib.util.spec_from_file_location("wisdom_original", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def annotations():
    tree = ast.parse((SOURCE / "scripts/train_models/train_rnn_models.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "annotations_for_files" for t in node.targets
        ):
            original = ast.literal_eval(node.value)
            return {label: [str(ROOT / "data/raw/wisdom" / p.split("../../data/")[1])
                            for p in paths] for label, paths in original.items()}
    raise RuntimeError("Missing original file annotations")


def prepare(data_dir=DATA, variant="original_50x50"):
    import numpy as np
    from sklearn.model_selection import train_test_split
    module = original_module()
    window, features = (100, 48) if variant == "paper_100x48" else (50, 50)
    data_dir = Path(data_dir)
    # Observed logs have guard zeros at 0:6 and 59:64, DC at 32.
    # Interpret their 64-bin order as centered -32..31. Legacy 20-MHz
    # active carriers -26..-1,+1..26 minus pilots -21,-7,+7,+21 = 48.
    pilots = [11, 25, 39, 53]
    selected_bins = [i for i in list(range(6, 32)) + list(range(33, 59)) if i not in pilots]
    assert len(selected_bins) == 48 and len(set(selected_bins)) == 48
    selected = annotations()
    download = json.loads((ROOT / "data/raw/wisdom/download_manifest.json").read_text())
    known = {r["relative_path"]: r for r in download["files"]}
    for paths in selected.values():
        for path in paths:
            p = Path(path)
            record = known[str(p.relative_to(ROOT / "data/raw/wisdom"))]
            if sha256(p) != record["sha256"]:
                raise RuntimeError("Raw file SHA256 mismatch: " + path)
    data_dir.mkdir(parents=True, exist_ok=True)
    if (data_dir / "manifest.json").exists():
        raise RuntimeError("Prepared data already exists; use train subcommand")
    files, window_files, offsets, labels, times, first_examples = [], [], [], [], [], []
    transform = module.preprocess.get_csi_spectogram_from_esp_df
    parse = module.preprocess.get_df_from_esp_log
    current = {}
    carrier_audit = []

    if variant == "paper_100x48":
        def transform(frame):
            iq = np.asarray(frame.loc[~frame.iq_vals.isnull(), "iq_vals"].tolist())
            full = iq[:, ::2] + 1j * iq[:, 1::2]
            zero_fraction = (full == 0).mean(axis=0)
            carrier_audit.append({"path": str(Path(current["path"]).relative_to(ROOT)),
                                  "zero_fraction_per_bin": zero_fraction.tolist(),
                                  "mean_amplitude_per_bin": np.abs(full).mean(axis=0).tolist()})
            return full[:, selected_bins]

        original_segmenter = module.preprocess.get_annotated_csi_segments_from_esp_logs

        def segment_100(annotations_for_files, segment_length, flatten):
            if segment_length != 50:
                raise RuntimeError("Unexpected change in original loader")
            return original_segmenter(annotations_for_files, window, flatten)

        module.preprocess.get_annotated_csi_segments_from_esp_logs = segment_100

    def tracked_parse(path):
        skipped, errors, frame = parse(path)
        current.update(path=path, skipped=skipped, errors=errors)
        return skipped, errors, frame

    def tracked_transform(frame):
        spectrum = transform(frame)
        mask = ~frame.iq_vals.isnull()
        packet_times = frame.loc[mask, "local_timestamp"].to_numpy(dtype=np.float64)
        cut = spectrum[1500:-1500]
        count = len(cut) // window
        file_id = len(files)
        label = next(k for k, paths in selected.items() if current["path"] in paths)
        files.append({"file_id": file_id, "path": str(Path(current["path"]).relative_to(ROOT)),
                      "label": label, "parsed_rows": len(frame), "valid_iq_rows": len(spectrum),
                      "skipped_rows": current["skipped"], "rows_with_missing_fields": current["errors"],
                      "windows": count, "discarded_tail_packets": len(cut) % window,
                      "sha256": sha256(Path(current["path"]))})
        first_examples.append((len(labels), np.abs(cut[:window]).astype(np.float32)))
        labels.extend([label] * count)
        window_files.extend([file_id] * count)
        offsets.extend(range(count))
        times.append(packet_times[1500:1500 + count * window].reshape(count, window))
        return spectrum

    module.preprocess.get_df_from_esp_log = tracked_parse
    module.preprocess.get_csi_spectogram_from_esp_df = tracked_transform
    # Reuse original amplitude conversion, clipping and split. The paper
    # variant overrides only complex carrier selection and packet window size.
    arrays = module.load_data(selected)
    x_train, x_val, x_test, y_train, y_val, y_test = arrays
    indices = np.arange(len(labels))
    train_ids, test_ids = train_test_split(indices, train_size=0.90, shuffle=True, random_state=1)
    train_ids, val_ids = train_test_split(train_ids, train_size=0.90, shuffle=True, random_state=1)
    split_ids = {"train": train_ids, "validation": val_ids, "test": test_ids}
    all_labels = np.asarray(labels, dtype=np.int64)
    clipped_max = float(max(x.max() for x in (x_train, x_val, x_test)))
    all_times = np.concatenate(times)
    for split, x, y in [("train", x_train, y_train), ("validation", x_val, y_val), ("test", x_test, y_test)]:
        ids = split_ids[split]
        assert x.shape == (len(ids), window, features) and y.shape == (len(ids), 6)
        assert np.isfinite(x).all() and np.array_equal(y.argmax(axis=1), all_labels[ids])
        for source_id, expected in first_examples:
            positions = np.flatnonzero(ids == source_id)
            if len(positions):
                assert np.array_equal(x[positions[0]], np.minimum(expected, clipped_max))
        np.save(data_dir / f"{split}_x.npy", x)
        # Replace this cache's links rather than overwriting shared metadata.
        label_tmp = data_dir / f"{split}_y.npy.tmp"
        with label_tmp.open("wb") as handle:
            np.save(handle, y)
        label_tmp.replace(data_dir / f"{split}_y.npy")
        provenance_tmp = data_dir / f"{split}_provenance.npz.tmp"
        with provenance_tmp.open("wb") as handle:
            np.savez(handle, window_id=ids,
                     file_id=np.asarray(window_files)[ids], window_in_file=np.asarray(offsets)[ids],
                     local_timestamp_us=all_times[ids])
        provenance_tmp.replace(data_dir / f"{split}_provenance.npz")
    assert not set(train_ids) & set(val_ids) and not set(train_ids) & set(test_ids)
    assert not set(val_ids) & set(test_ids)
    report = {"protocol": f"{variant}, 18 files, original all-data percentile clipping and window split",
              "variant": variant, "input_shape": [window, features],
              "source_commit": (SOURCE / "commit.txt").read_text().strip(),
              "files": files, "total_windows": len(labels), "clipping_value_observed": clipped_max,
              "splits": {s: {"windows": len(ids), "class_counts": np.bincount(all_labels[ids], minlength=6).tolist()}
                         for s, ids in split_ids.items()},
              "checks": {"raw_sha256_verified": True, "original_loader_used": variant == "original_50x50",
                         "original_parser_clipping_and_split_used": True,
                         "first_window_of_every_file_exactly_verified": True,
                         "window_ids_disjoint": True, "recordings_disjoint": False},
              "source_sha256": {str(p.relative_to(SOURCE)): sha256(p) for p in [
                  SOURCE / "scripts/train_models/train_rnn_models.py", SOURCE / "scripts/data_related/preprocess.py"]},
              "artifacts": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)}
                            for p in data_dir.iterdir() if p.suffix in (".npy", ".npz")}}
    if variant == "paper_100x48":
        report["carrier_selection"] = {"selected_zero_based_complex_bins": selected_bins,
            "excluded_pilot_bins": pilots, "interpreted_signed_subcarriers": [i - 32 for i in selected_bins],
            "ordering": "centered FFT bin order inferred from null-carrier pattern in the logs",
            "assumption": "48 data bins inferred; exact author selection is unpublished",
            "reference": "https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-guides/wifi-driver/wifi-vendor-features.html",
            "per_file_audit": carrier_audit}
    write_json(data_dir / "manifest.json", report)
    print(json.dumps(report["splits"], indent=2), flush=True)


def build_mean_lstm(shape):
    """Same layers/initializers as the author's model, with state averaging."""
    import keras
    amplitude = keras.Input(shape=shape)
    value = keras.layers.BatchNormalization()(amplitude)
    value = keras.layers.LSTM(70, return_sequences=True)(value)
    value = keras.layers.LSTM(35, return_sequences=True)(value)
    value = keras.layers.GlobalAveragePooling1D(name="mean_states")(value)
    output = keras.layers.Dense(6, activation="softmax")(value)
    model = keras.Model(amplitude, output)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def train(run, seed, data_dir=DATA, variant="original_50x50", temporal="lstm", readout="last", learning_rate=None,
          time_mode="measured", time_scale="seconds", validation_only=False, initial_weights_path=None):
    if learning_rate is not None and (not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("Learning rate must be finite and positive")
    if temporal == "lstm" and (time_mode != "measured" or time_scale != "seconds"):
        raise ValueError("LSTM has no elapsed-time input")
    import numpy as np
    import tensorflow as tf
    import keras
    import sklearn
    module = original_module()
    run.mkdir(parents=True, exist_ok=True)
    if (run / "history.csv").exists():
        raise RuntimeError("Run already contains training history")
    devices = tf.config.list_physical_devices("GPU")
    if not devices:
        raise RuntimeError("No TensorFlow GPU; abort rather than silently train on CPU")
    for device in devices:
        tf.config.experimental.set_memory_growth(device, True)
    tf.config.experimental.enable_tensor_float_32_execution(False)
    tf.keras.utils.set_random_seed(seed)
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text())
    for name, info in manifest["artifacts"].items():
        if sha256(data_dir / name) != info["sha256"]:
            raise RuntimeError("Prepared array integrity failure: " + name)
    x = {s: np.load(data_dir / f"{s}_x.npy") for s in ("train", "validation", "test")}
    y = {s: np.load(data_dir / f"{s}_y.npy") for s in x}
    shape = (100, 48) if variant == "paper_100x48" else (50, 50)
    assert tuple(x["train"].shape[1:]) == shape
    assert manifest.get("variant", "original_50x50") == variant
    model_inputs = x
    if temporal != "lstm":
        if temporal == "cfc":
            from wisdom_cfc_tf import build_model, verify_reference
            setup = "cfc_setup" if variant == "paper_100x48" else "cfc_setup_50x50"
            reference = ROOT / "results/wisdom" / setup / f"torch_reference_seed{seed}.npz"
            parity = verify_reference(reference)
        else:
            import wisdom_liquid_tf
            setup = "liquid_setup" if variant == "paper_100x48" else "liquid_setup_50x50"
            reference = ROOT / f"results/wisdom/{setup}/{'ncp' if temporal == 'cfc_ncp' else 'ltc'}_reference_seed{seed}.npz"
            parity = wisdom_liquid_tf.verify_reference(reference, temporal)
        write_json(run / "cell_parity.json", {"passed": True, "max_absolute_errors": parity})
        model_inputs = {}
        for split in x:
            with np.load(data_dir / f"{split}_provenance.npz") as provenance:
                times_us = provenance["local_timestamp_us"]
            delta = np.zeros(times_us.shape, dtype=np.float64)
            delta[:, 1:] = np.diff(times_us, axis=1) / 1e6
            if not np.isfinite(delta).all() or np.any(delta[:, 1:] <= 0):
                raise RuntimeError("Invalid packet intervals")
            model_inputs[split] = {"amplitudes": x[split], "delta_seconds": delta.astype(np.float32)[..., None]}
        # Exclude first zero of each window; use only training timestamps for scale.
        with np.load(data_dir / "train_provenance.npz") as provenance:
            train_interval_mean = float((np.diff(provenance["local_timestamp_us"], axis=1) / 1e6).mean())
        for inputs in model_inputs.values():
            dt = inputs["delta_seconds"]
            if time_mode == "constant":
                dt[:, 1:] = train_interval_mean
            if time_scale == "train_mean":
                dt /= train_interval_mean
        model = build_model(shape, reference, readout=readout) if temporal == "cfc" else wisdom_liquid_tf.build_model(shape, reference, temporal, readout=readout)
        expected = {"cfc": 42108, "cfc_ncp": 26367, "ltc": 60844} if variant == "paper_100x48" else {"cfc": 42244, "cfc_ncp": 26765, "ltc": 61556}
        assert model.count_params() == expected[temporal], (temporal, model.count_params())
    else:
        model = build_mean_lstm(shape) if readout == "mean" else module.create_rnn(shape, 6, [70, 35])
        assert model.count_params() == (48568 if variant == "paper_100x48" else 49136)
    if initial_weights_path is not None:
        with np.load(initial_weights_path, allow_pickle=False) as saved_initial:
            initial = [saved_initial[f"weight_{i}"].copy() for i in range(len(model.get_weights()))]
        assert [v.shape for v in initial] == [v.shape for v in model.get_weights()]
        model.set_weights(initial)
    model_name = {"lstm": "har_rnn_70_35", "cfc": "cfc_70_35", "cfc_ncp": "cfc_ncp_70", "ltc": "ltc_70_35"}[temporal]
    if learning_rate is not None:
        model.optimizer.learning_rate.assign(learning_rate)
    config = {"model": model_name, "hidden_sizes": [70, 35], "parameters": model.count_params(),
              "input_shape": list(shape), "variant": variant, "source_commit": manifest["source_commit"],
              "seed": seed, "batch_size": 8, "max_epochs": 100,
              "optimizer": keras.optimizers.serialize(model.optimizer),
              "tensorflow": tf.__version__, "keras": keras.__version__, "numpy": np.__version__,
              "sklearn": sklearn.__version__, "python": sys.version,
              "gpu_devices": [d.name for d in devices], "pid": os.getpid(),
              "prepared_data_dir": str(data_dir),
              "prepared_manifest_sha256": sha256(data_dir / "manifest.json"),
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "deviations": ["Paper says 100x48; published source and saved artifacts use 50x50",
                             "TF 2.15.1 / Keras 2.15.0 runtime; examined author artifacts use Keras 2.13.1",
                             "Explicit initialization seed; original code does not set one"],
              "evaluation_split": "validation" if validation_only else "test",
              "evaluation": "Validation only after original early stopping; no test metrics" if validation_only else "single held-out test evaluation after original validation early stopping; no test selection"}
    if initial_weights_path is not None:
        config["initial_weights_override"] = {"path": str(initial_weights_path), "sha256": sha256(initial_weights_path)}
    if temporal != "lstm":
        config["time_input"] = {"mode": time_mode, "scale": time_scale,
            "training_mean_seconds": train_interval_mean, "first_delta": 0.0,
            "unit": "dimensionless training-mean intervals" if time_scale == "train_mean" else "seconds"}
    write_json(run / "config.json", config)
    if learning_rate is not None:
        config["learning_rate_override"] = learning_rate
        config["deviations"].append(f"Adam learning rate set to {learning_rate}; other optimizer settings unchanged")
        write_json(run / "config.json", config)
    if temporal == "lstm":
        config["lstm"] = {"readout": readout,
            "aggregation": "Arithmetic mean of every second-layer state" if readout == "mean" else "Last second-layer state"}
        if readout == "mean":
            config["deviations"].append("Classify arithmetic mean of all second-layer LSTM states; unchanged parameter count and initializers")
        write_json(run / "config.json", config)
    if variant == "paper_100x48":
        config["deviations"][0] = "Paper input shape 100x48; exact author carrier indices unknown, selection inferred from 52 occupied bins minus four standard pilots"
        config["carrier_selection"] = manifest["carrier_selection"]
        config["comparison_note"] = "Same split algorithm and RNG, different windows/test examples from 50x50; not a paired comparison"
        write_json(run / "config.json", config)
    if temporal == "cfc":
        config["cfc"] = {"mode": "default", "activation": "lecun_tanh", "backbone_units": 64,
                         "backbone_layers": 1, "backbone_dropout": 0.0, "mixed_memory": False,
                         "time_unit": config["time_input"]["unit"], "first_delta": 0.0,
                         "time_conversion": "float64 difference of stored microseconds divided by 1e6, then float32",
                         "initialization": f"Actual ncps.torch cells and linear classifier, torch.manual_seed({seed})",
                         "torch_reference_sha256": sha256(reference), "tensorflow_adapter_verified": True,
                         "jit_compile": True, "readout": readout,
                         "aggregation": "Arithmetic mean of every second-layer state" if readout == "mean" else "Last second-layer state"}
        if readout == "mean":
            config["deviations"].append("Classify the arithmetic mean of all second-layer states instead of the last state; no extra parameters")
        config["deviations"].extend(["Replace LSTM70->35 with exact ncps.torch CfC default equations via validated TensorFlow adapter",
                                    f"CfC has {model.count_params()} parameters vs LSTM{48568 if variant == 'paper_100x48' else 49136}; state sizes equal, parameter counts differ",
                                    "Measured elapsed seconds supplied to both CfC layers; LSTM has no time input",
                                    "XLA compilation enabled for the custom CfC recurrence"])
        write_json(run / "config.json", config)
    elif temporal in ("cfc_ncp", "ltc"):
        config["hidden_sizes"] = [70] if temporal == "cfc_ncp" else [70, 35]
        config["trainable_parameters"] = sum(int(w.shape.num_elements()) for w in model.trainable_weights)
        config[temporal] = {"time_unit": "seconds", "first_delta_input": 0.0,
            "reference_sha256": sha256(reference), "tensorflow_adapter_verified": True,
            "jit_compile": True, "initialization": f"Actual ncps.torch cells, torch.manual_seed({seed})",
            "readout": readout}
        if temporal == "cfc_ncp":
            config[temporal].update(units=70, outputs=6, layer_sizes=[39, 25, 6],
                wiring="AutoNCP", sparsity_level=0.2, wiring_seed=22222,
                classifier="Mean motor logits then softmax" if readout == "mean" else "Motor neuron outputs directly as logits; softmax only")
        else:
            config[temporal].update(ode_unfolds=6, implicit_param_constraints=True,
                min_delta_seconds=1e-6, output="raw state propagated as in src/models/ltc.py",
                parameter_note="Includes fixed masks and unused source output affine parameters; not budget-matched")
        config["deviations"].extend([f"Replace LSTM with project {temporal} equations via checked TensorFlow adapter",
            "Measured seconds supplied; same prepared windows and split as LSTM/CfC",
            "Parameter counts and initialization differ between model families",
            "XLA compilation enabled for custom recurrence"])
        write_json(run / "config.json", config)
    (run / "architecture.json").write_text(model.to_json())
    np.savez(run / "initial_weights.npz", **{f"weight_{i}": value for i, value in enumerate(model.get_weights())})
    model.summary(print_fn=lambda line: print(line, flush=True))

    class Status(keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            self.started = time.monotonic()

        def on_epoch_end(self, epoch, logs=None):
            status = {"stage": "training", "completed_epochs": epoch + 1, "max_epochs": 100,
                      "epoch_seconds": time.monotonic() - self.started, "pid": os.getpid(),
                      "metrics": {k: float(v) for k, v in (logs or {}).items()}}
            write_json(run / "status.json", status)
            print(json.dumps(status), flush=True)

    early = module.EarlyStopping(monitor="val_loss", min_delta=0.0001, patience=10,
                                 verbose=1, mode="min", baseline=None,
                                 restore_best_weights=True, start_from_epoch=5)
    write_json(run / "status.json", {"stage": "starting", "pid": os.getpid(), "completed_epochs": 0})
    started = time.monotonic()
    history = model.fit(model_inputs["train"], y["train"], batch_size=8, epochs=100, verbose=2,
                        validation_data=(model_inputs["validation"], y["validation"]),
                        callbacks=[early, keras.callbacks.CSVLogger(str(run / "history.csv")), Status()])
    evaluation_split = "validation" if validation_only else "test"
    evaluation = model.evaluate(model_inputs[evaluation_split], y[evaluation_split], verbose=0, return_dict=True)
    predictions = model.predict(model_inputs[evaluation_split], verbose=0)
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
    truth = y[evaluation_split].argmax(axis=1)
    predicted = predictions.argmax(axis=1)
    np.savez(run / f"{evaluation_split}_predictions.npz", probabilities=predictions, truth=truth, predicted=predicted)
    result = {"stage": "completed", "epochs": len(history.history["loss"]),
              "seconds": time.monotonic() - started, "evaluation_split": evaluation_split,
              evaluation_split: {k: float(v) for k, v in evaluation.items()},
              f"{evaluation_split}_accuracy_sample_weighted": float(accuracy_score(truth, predicted)),
              f"{evaluation_split}_macro_f1": float(f1_score(truth, predicted, average="macro")),
              "confusion_matrix": confusion_matrix(truth, predicted, labels=list(range(6))).tolist(),
              "classification_report": classification_report(truth, predicted, labels=list(range(6)), output_dict=True, zero_division=0),
              "minimum_val_loss_epoch_after_warmup": int(np.argmin(history.history["val_loss"][5:]) + 6),
              "early_stopping_best_epoch": int(early.best_epoch + 1),
              "weights_match_early_stopping_best": all(np.array_equal(a, b) for a, b in
                                                        zip(model.get_weights(), early.best_weights)),
              "note": "Original EarlyStopping rules; weights_match_early_stopping_best records whether evaluated weights match its best checkpoint; no test-based model selection"}
    model.save(str(run / model_name))
    write_json(run / "metrics.json", result)
    write_json(run / "status.json", dict(stage="completed", completed_epochs=result["epochs"], pid=os.getpid()))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "train"])
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--variant", choices=["original_50x50", "paper_100x48"], default="original_50x50")
    parser.add_argument("--temporal", choices=["lstm", "cfc", "cfc_ncp", "ltc"], default="lstm")
    parser.add_argument("--readout", choices=["last", "mean"], default="last")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--time-mode", choices=["measured", "constant"], default="measured")
    parser.add_argument("--time-scale", choices=["seconds", "train_mean"], default="seconds")
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    data_dir = DATA if args.variant == "original_50x50" else ROOT / "data/processed/wisdom/paper_shape_100x48"
    if args.stage == "prepare":
        prepare(data_dir, args.variant)
    elif args.run_dir:
        try:
            train(args.run_dir.resolve(), args.seed, data_dir, args.variant, args.temporal, args.readout,
                  args.learning_rate, args.time_mode, args.time_scale, args.validation_only)
        except Exception as exc:
            args.run_dir.mkdir(parents=True, exist_ok=True)
            write_json(args.run_dir / "status.json", {"stage": "failed", "error": str(exc), "pid": os.getpid()})
            raise
    else:
        parser.error("train requires --run-dir")
