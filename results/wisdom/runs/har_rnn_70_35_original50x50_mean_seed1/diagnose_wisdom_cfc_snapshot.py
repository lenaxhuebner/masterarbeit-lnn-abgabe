"""Inspect saved WISDOM models on train/validation only; no new training."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
import numpy as np
import tensorflow as tf
import wisdom_cfc_tf  # Register the checked saved-model cell.

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/wisdom/paper_shape_100x48"
OUT = ROOT / "results/wisdom/cfc_diagnostics"


def main():
    global DATA, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["paper_100x48", "original_50x50"], default="paper_100x48")
    parser.add_argument("--cfc-run", type=Path)
    parser.add_argument("--lstm-run", type=Path)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    original = args.variant == "original_50x50"
    if original:
        DATA = ROOT / "data/processed/wisdom/original_code_50x50"
        OUT = ROOT / "results/wisdom/cfc_diagnostics_50x50"
    if args.out_dir:
        OUT = args.out_dir.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    for device in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(device, True)
    tf.config.experimental.enable_tensor_float_32_execution(False)
    models = {
        "lstm": tf.keras.models.load_model((args.lstm_run.resolve() if args.lstm_run else ROOT / "results/wisdom/runs" / ("har_rnn_70_35_original_seed1" if original else "har_rnn_70_35_paper100x48_seed1")) / "har_rnn_70_35", compile=False),
        "cfc": tf.keras.models.load_model((args.cfc_run.resolve() if args.cfc_run else ROOT / "results/wisdom/runs" / ("cfc_70_35_original50x50_seconds_seed1" if original else "cfc_70_35_paper100x48_seconds_seed1")) / "cfc_70_35", compile=False),
    }
    x = {s: np.load(DATA / f"{s}_x.npy") for s in ["train", "validation"]}
    y = {s: np.load(DATA / f"{s}_y.npy").argmax(axis=1) for s in x}
    delta = {}
    for split in x:
        with np.load(DATA / f"{split}_provenance.npz") as p:
            times = p["local_timestamp_us"]
        dt = np.zeros(times.shape)
        dt[:, 1:] = np.diff(times, axis=1) / 1e6
        delta[split] = dt.astype(np.float32)[..., None]
    report = {"scope": "Saved checkpoints; train and validation only; no training, tuning or new test evaluation",
              "models": {}, "gradient_scope": "Local input sensitivity of validation crossentropy on first 64 validation windows; inference BatchNorm; not a global memory-capacity proof"}
    for name, model in models.items():
        result = {}
        for split in x:
            inputs = x[split] if name == "lstm" else {"amplitudes": x[split], "delta_seconds": delta[split]}
            prediction = model.predict(inputs, batch_size=128, verbose=0)
            result[split] = {"accuracy": float((prediction.argmax(axis=1) == y[split]).mean()),
                             "crossentropy": float(-np.log(np.clip(prediction[np.arange(len(prediction)), y[split]], 1e-7, 1)).mean())}
            if name == "cfc" and split == "validation":
                constant = np.full_like(delta[split], float(delta["train"][:, 1:].mean()))
                constant[:, 0] = 0
                alternative = model.predict({"amplitudes": x[split], "delta_seconds": constant}, batch_size=128, verbose=0)
                result["validation_constant_time_inference_only"] = {
                    "constant_seconds": float(constant[0, 1, 0]),
                    "accuracy": float((alternative.argmax(axis=1) == y[split]).mean()),
                    "changed_predictions": int((alternative.argmax(axis=1) != prediction.argmax(axis=1)).sum()),
                    "windows": len(prediction),
                    "mean_absolute_probability_change": float(np.abs(alternative - prediction).mean()),
                    "note": "Inference-only diagnostic on same trained checkpoint; not a separately trained constant-time ablation"}
        inputs = tf.convert_to_tensor(x["validation"][:64])
        with tf.GradientTape() as tape:
            tape.watch(inputs)
            model_input = inputs if name == "lstm" else {"amplitudes": inputs, "delta_seconds": tf.convert_to_tensor(delta["validation"][:64])}
            prediction = model(model_input, training=False)
            selected = tf.gather(prediction, y["validation"][:64], axis=1, batch_dims=1)
            loss = -tf.reduce_sum(tf.math.log(tf.clip_by_value(selected, 1e-7, 1)))
        gradient = tape.gradient(loss, inputs).numpy()
        magnitude = np.linalg.norm(gradient.astype(np.float64), axis=2)
        profile = magnitude / np.maximum(magnitude.sum(axis=1, keepdims=True), 1e-300)
        result["gradient_input_sensitivity"] = {
            "windows": 64,
            "mean_fraction_by_last_packets": {str(n): float(profile[:, -n:].sum(axis=1).mean()) for n in [1, 5, 10, 25, 50]},
            "mean_fraction_by_packet": profile.mean(axis=0).tolist(),
            "finite": bool(np.isfinite(gradient).all())}
        report["models"][name] = result
        print(name, json.dumps({k: v for k, v in result.items() if k != "gradient_input_sensitivity"}), flush=True)
        print(name, result["gradient_input_sensitivity"]["mean_fraction_by_last_packets"], flush=True)
    (OUT / "diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
