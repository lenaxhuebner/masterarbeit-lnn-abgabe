"""Train paired CfC time policies on genuinely shortened packet sequences."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

from wisdom_loss_augmentation import OUT, DATA, ROOT, RUNS, RATES, VALIDATION_MASK_SEED, folder, load_data, training_stream, validation_plan, validation_stream, dataset
from wisdom_overnight_common import inputs_for, save


def train(mode, seed):
    import numpy as np
    import tensorflow as tf
    import keras
    from sklearn.metrics import accuracy_score, f1_score
    from run_wisdom_original import original_module, sha256
    from wisdom_cfc_tf import build_model, verify_reference
    run = RUNS / folder(mode, seed)
    run.mkdir(exist_ok=True)
    if (run / "history.csv").exists():
        raise RuntimeError("Refusing to overwrite training history")
    module = original_module()
    devices = tf.config.list_physical_devices("GPU")
    if not devices:
        raise RuntimeError("GPU required; no silent CPU fallback")
    for device in devices:
        tf.config.experimental.set_memory_growth(device, True)
    tf.config.experimental.enable_tensor_float_32_execution(False)
    tf.keras.utils.set_random_seed(seed)
    manifest = json.loads((DATA / "manifest.json").read_text())
    for name, info in manifest["artifacts"].items():
        assert sha256(DATA / name) == info["sha256"], name
    data = load_data()
    training_mean = float((np.diff(data["train"][2], axis=1) / 1e6).mean())
    reference = ROOT / f"results/wisdom/cfc_setup_50x50/torch_reference_seed{seed}.npz"
    parity = verify_reference(reference)
    model = build_model((None, 50), reference, readout="mean")
    assert model.count_params() == 42244
    model.optimizer.learning_rate.assign(.0003)
    # GPU preflight verifies XLA on all actual sequence lengths before launch.
    assert json.loads((OUT / "preflight_gpu.json").read_text())["jit_compile"]
    groups = validation_plan(len(data["validation"][0]))
    payload = {f"window_ids_{i}": ids for i, (ids, _) in enumerate(groups)}
    payload.update({f"packet_ids_{i}": packets for i, (_, packets) in enumerate(groups)})
    np.savez_compressed(run / "mixed_validation_masks.npz", **payload)
    mask_hash = hashlib.sha256()
    for ids, packets in groups:
        mask_hash.update(ids.astype("<i8").tobytes())
        mask_hash.update(packets.astype("u1").tobytes())
    config = dict(model="cfc_70_35", seed=seed, input_shape=[None, 50], original_window_shape=[50, 50],
        hidden_sizes=[70, 35], parameters=model.count_params(), batch_size=8, max_epochs=100,
        prepared_data_dir=str(DATA), prepared_manifest_sha256=sha256(DATA / "manifest.json"),
        optimizer=keras.optimizers.serialize(model.optimizer), tensorflow=tf.__version__, keras=keras.__version__,
        time_input=dict(mode=mode, scale="seconds", training_mean_seconds=training_mean, first_delta=0.0),
        cfc=dict(readout="mean", backbone_units=64, backbone_layers=1, mixed_memory=False,
                 torch_reference_sha256=sha256(reference), mode="default"),
        augmentation=dict(rates=RATES, rate_schedule="Balanced random permutation of rate IDs over batches each epoch",
            patterns=["iid_fixed_count", "single_block"], endpoints_retained=True, padding=False,
            stream_seed=seed, epoch_plan_seed_sequence=["training_seed", "zero_based_epoch", 72139], fresh_masks_each_epoch=True),
        validation=dict(scope="validation only; no test arrays loaded", selection="Fixed mixed-loss validation crossentropy",
            windows=1365, windows_per_rate=[len(ids) for ids, _ in groups], mask_seed=VALIDATION_MASK_SEED,
            semantic_mask_sha256=mask_hash.hexdigest()),
        early_stopping=dict(min_delta=.0001, patience=10, start_from_epoch=5,
            restore_best_weights=True, restore_also_at_epoch_cap=True),
        source_commit=manifest["source_commit"], pid=os.getpid(), created_at_utc=datetime.now(timezone.utc).isoformat())
    save(run / "config.json", config)
    save(run / "cell_parity.json", dict(passed=True, max_absolute_errors=parity))
    np.savez(run / "initial_weights.npz", **{f"weight_{i}": weight for i, weight in enumerate(model.get_weights())})
    (run / "architecture.json").write_text(model.to_json())
    train_dataset = dataset(lambda: training_stream(data["train"], mode, seed, training_mean, run / "augmentation_epochs.jsonl"))
    validation_dataset = dataset(lambda: validation_stream(data["validation"], mode, training_mean, groups))

    class Status(keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            self.started = time.monotonic()

        def on_epoch_end(self, epoch, logs=None):
            status = dict(stage="training", pid=os.getpid(), completed_epochs=epoch + 1, max_epochs=100,
                epoch_seconds=time.monotonic() - self.started, metrics={key: float(value) for key, value in (logs or {}).items()})
            save(run / "status.json", status)
            print(json.dumps(status), flush=True)

    early = module.EarlyStopping(monitor="val_loss", min_delta=.0001, patience=10, verbose=1,
        mode="min", restore_best_weights=True, start_from_epoch=5)
    save(run / "status.json", dict(stage="starting", pid=os.getpid(), completed_epochs=0))
    started = time.monotonic()
    history = model.fit(train_dataset, epochs=100, steps_per_epoch=math.ceil(len(data["train"][0]) / 8),
        validation_data=validation_dataset, callbacks=[early, keras.callbacks.CSVLogger(str(run / "history.csv")), Status()], verbose=2)
    if early.best_weights is None:
        raise RuntimeError("No finite best validation checkpoint")
    model.set_weights(early.best_weights)
    if not all(np.isfinite(weight).all() for weight in model.get_weights()):
        raise RuntimeError("Non-finite checkpoint weights")
    mixed_probabilities = model.predict(validation_dataset, verbose=0)
    mixed_truth = np.concatenate([data["validation"][1][ids] for ids, _ in groups]).argmax(axis=1)
    clean_inputs = inputs_for(config, data["validation"][0], data["validation"][2])
    clean_probabilities = model.predict(clean_inputs, batch_size=128, verbose=0)
    clean_truth = data["validation"][1].argmax(axis=1)
    metrics = dict(stage="completed", epochs=len(history.history["loss"]), seconds=time.monotonic() - started,
        early_stopping_best_epoch=int(early.best_epoch + 1), evaluated_epoch=int(early.best_epoch + 1),
        weights_match_early_stopping_best=True, scope="validation only", selection="mixed_validation_loss")
    for split, probabilities, truth in [("mixed_validation", mixed_probabilities, mixed_truth), ("clean_validation", clean_probabilities, clean_truth)]:
        assert probabilities.shape == (1365, 6)
        assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)
        predicted = probabilities.argmax(axis=1)
        np.savez_compressed(run / f"{split}_predictions.npz", probabilities=probabilities, truth=truth, predicted=predicted)
        metrics[split] = dict(accuracy=float(accuracy_score(truth, predicted)), macro_f1=float(f1_score(truth, predicted, average="macro")),
            crossentropy=float(-np.log(np.clip(probabilities[np.arange(len(truth)), truth], 1e-7, 1)).mean()))
    model.save(run / "cfc_70_35")
    save(run / "metrics.json", metrics)
    save(run / "status.json", dict(stage="completed", pid=os.getpid(), completed_epochs=metrics["epochs"]))
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["measured", "constant"], required=True)
    parser.add_argument("--seed", type=int, choices=[1, 2, 3], required=True)
    args = parser.parse_args()
    try:
        train(args.mode, args.seed)
    except Exception as exc:
        run = RUNS / folder(args.mode, args.seed)
        run.mkdir(exist_ok=True)
        save(run / "status.json", dict(stage="failed", pid=os.getpid(), error=repr(exc)))
        raise
