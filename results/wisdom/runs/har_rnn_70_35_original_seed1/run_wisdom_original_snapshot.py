"""Prepare and train the published WISDOM har_rnn_70_35 code reference.

Use the TensorFlow Python environment recorded in results/wisdom/README.md.
Original model, data loader, preprocessing and early stopping are reused.
"""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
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


def prepare():
    import numpy as np
    from sklearn.model_selection import train_test_split
    module = original_module()
    selected = annotations()
    download = json.loads((ROOT / "data/raw/wisdom/download_manifest.json").read_text())
    known = {r["relative_path"]: r for r in download["files"]}
    for paths in selected.values():
        for path in paths:
            p = Path(path)
            record = known[str(p.relative_to(ROOT / "data/raw/wisdom"))]
            if sha256(p) != record["sha256"]:
                raise RuntimeError("Raw file SHA256 mismatch: " + path)
    DATA.mkdir(parents=True, exist_ok=True)
    if (DATA / "manifest.json").exists():
        raise RuntimeError("Prepared data already exists; use train subcommand")
    files, window_files, offsets, labels, times, first_examples = [], [], [], [], [], []
    transform = module.preprocess.get_csi_spectogram_from_esp_df
    parse = module.preprocess.get_df_from_esp_log
    current = {}

    def tracked_parse(path):
        skipped, errors, frame = parse(path)
        current.update(path=path, skipped=skipped, errors=errors)
        return skipped, errors, frame

    def tracked_transform(frame):
        spectrum = transform(frame)
        mask = ~frame.iq_vals.isnull()
        packet_times = frame.loc[mask, "local_timestamp"].to_numpy(dtype=np.float64)
        cut = spectrum[1500:-1500]
        count = len(cut) // 50
        file_id = len(files)
        label = next(k for k, paths in selected.items() if current["path"] in paths)
        files.append({"file_id": file_id, "path": str(Path(current["path"]).relative_to(ROOT)),
                      "label": label, "parsed_rows": len(frame), "valid_iq_rows": len(spectrum),
                      "skipped_rows": current["skipped"], "rows_with_missing_fields": current["errors"],
                      "windows": count, "discarded_tail_packets": len(cut) % 50,
                      "sha256": sha256(Path(current["path"]))})
        first_examples.append((len(labels), np.abs(cut[:50]).astype(np.float32)))
        labels.extend([label] * count)
        window_files.extend([file_id] * count)
        offsets.extend(range(count))
        times.append(packet_times[1500:1500 + count * 50].reshape(count, 50))
        return spectrum

    module.preprocess.get_df_from_esp_log = tracked_parse
    module.preprocess.get_csi_spectogram_from_esp_df = tracked_transform
    # Run the unchanged original loading, amplitude conversion, clipping and split.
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
        assert x.shape == (len(ids), 50, 50) and y.shape == (len(ids), 6)
        assert np.isfinite(x).all() and np.array_equal(y.argmax(axis=1), all_labels[ids])
        for source_id, expected in first_examples:
            positions = np.flatnonzero(ids == source_id)
            if len(positions):
                assert np.array_equal(x[positions[0]], np.minimum(expected, clipped_max))
        np.save(DATA / f"{split}_x.npy", x)
        np.save(DATA / f"{split}_y.npy", y)
        np.savez(DATA / f"{split}_provenance.npz", window_id=ids,
                 file_id=np.asarray(window_files)[ids], window_in_file=np.asarray(offsets)[ids],
                 local_timestamp_us=all_times[ids])
    assert not set(train_ids) & set(val_ids) and not set(train_ids) & set(test_ids)
    assert not set(val_ids) & set(test_ids)
    report = {"protocol": "unchanged original loader, 50x50, 18 files, all-data percentile clipping",
              "source_commit": (SOURCE / "commit.txt").read_text().strip(),
              "files": files, "total_windows": len(labels), "clipping_value_observed": clipped_max,
              "splits": {s: {"windows": len(ids), "class_counts": np.bincount(all_labels[ids], minlength=6).tolist()}
                         for s, ids in split_ids.items()},
              "checks": {"raw_sha256_verified": True, "original_loader_used": True,
                         "first_window_of_every_file_exactly_verified": True,
                         "window_ids_disjoint": True, "recordings_disjoint": False},
              "source_sha256": {str(p.relative_to(SOURCE)): sha256(p) for p in [
                  SOURCE / "scripts/train_models/train_rnn_models.py", SOURCE / "scripts/data_related/preprocess.py"]},
              "artifacts": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)}
                            for p in DATA.iterdir() if p.suffix in (".npy", ".npz")}}
    write_json(DATA / "manifest.json", report)
    print(json.dumps(report["splits"], indent=2), flush=True)


def train(run, seed):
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
    manifest = json.loads((DATA / "manifest.json").read_text())
    for name, info in manifest["artifacts"].items():
        if sha256(DATA / name) != info["sha256"]:
            raise RuntimeError("Prepared array integrity failure: " + name)
    x = {s: np.load(DATA / f"{s}_x.npy") for s in ("train", "validation", "test")}
    y = {s: np.load(DATA / f"{s}_y.npy") for s in x}
    model = module.create_rnn((50, 50), 6, [70, 35])
    assert model.count_params() == 49136
    config = {"model": "har_rnn_70_35", "lstm_units": [70, 35], "parameters": model.count_params(),
              "input_shape": [50, 50], "source_commit": manifest["source_commit"],
              "seed": seed, "batch_size": 8, "max_epochs": 100,
              "optimizer": keras.optimizers.serialize(model.optimizer),
              "tensorflow": tf.__version__, "keras": keras.__version__, "numpy": np.__version__,
              "sklearn": sklearn.__version__, "python": sys.version,
              "gpu_devices": [d.name for d in devices], "pid": os.getpid(),
              "prepared_manifest_sha256": sha256(DATA / "manifest.json"),
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "deviations": ["Paper says 100x48; published source and saved artifacts use 50x50",
                             "TF 2.15.1 / Keras 2.15.0 runtime; examined author artifacts use Keras 2.13.1",
                             "Explicit initialization seed; original code does not set one"],
              "evaluation": "single held-out test evaluation after original validation early stopping; no test selection"}
    write_json(run / "config.json", config)
    (run / "architecture.json").write_text(model.to_json())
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
    history = model.fit(x["train"], y["train"], batch_size=8, epochs=100, verbose=2,
                        validation_data=(x["validation"], y["validation"]),
                        callbacks=[early, keras.callbacks.CSVLogger(str(run / "history.csv")), Status()])
    evaluation = model.evaluate(x["test"], y["test"], verbose=0, return_dict=True)
    predictions = model.predict(x["test"], verbose=0)
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
    truth = y["test"].argmax(axis=1)
    predicted = predictions.argmax(axis=1)
    np.savez(run / "test_predictions.npz", probabilities=predictions, truth=truth, predicted=predicted)
    result = {"stage": "completed", "epochs": len(history.history["loss"]),
              "seconds": time.monotonic() - started, "test": {k: float(v) for k, v in evaluation.items()},
              "test_accuracy_sample_weighted": float(accuracy_score(truth, predicted)),
              "test_macro_f1": float(f1_score(truth, predicted, average="macro")),
              "confusion_matrix": confusion_matrix(truth, predicted, labels=list(range(6))).tolist(),
              "classification_report": classification_report(truth, predicted, labels=list(range(6)), output_dict=True, zero_division=0),
              "minimum_val_loss_epoch_after_warmup": int(np.argmin(history.history["val_loss"][5:]) + 6),
              "early_stopping_best_epoch": int(early.best_epoch + 1),
              "weights_match_early_stopping_best": all(np.array_equal(a, b) for a, b in
                                                        zip(model.get_weights(), early.best_weights)),
              "note": "Model weights restored by original EarlyStopping rules; no test-based model selection"}
    model.save(str(run / "har_rnn_70_35"))
    write_json(run / "metrics.json", result)
    write_json(run / "status.json", dict(stage="completed", completed_epochs=result["epochs"], pid=os.getpid()))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "train"])
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.run_dir:
        try:
            train(args.run_dir.resolve(), args.seed)
        except Exception as exc:
            args.run_dir.mkdir(parents=True, exist_ok=True)
            write_json(args.run_dir / "status.json", {"stage": "failed", "error": str(exc), "pid": os.getpid()})
            raise
    else:
        parser.error("train requires --run-dir")
