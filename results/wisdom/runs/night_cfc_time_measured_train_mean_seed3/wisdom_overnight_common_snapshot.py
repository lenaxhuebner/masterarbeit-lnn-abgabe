"""Fixed protocol and shared inputs for the WISDOM overnight comparison."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/wisdom/overnight_50x50"
RUNS = ROOT / "results/wisdom/runs"
DATA = ROOT / "data/processed/wisdom/original_code_50x50"
MODELS = ["lstm", "cfc", "cfc_ncp", "ltc"]
MODEL_NAMES = {"lstm": "har_rnn_70_35", "cfc": "cfc_70_35", "cfc_ncp": "cfc_ncp_70", "ltc": "ltc_70_35"}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def dense_folder(model, seed):
    prefix = "har_rnn_70_35_original50x50_mean" if model == "lstm" else "cfc_70_35_original50x50_mean_seconds"
    return f"{prefix}_lr3e4_seed{seed}"


def liquid_folder(model, seed):
    return f"night_{model}_50x50_mean_lr0003_seed{seed}"


def plan():
    jobs = []
    def liquid(seed):
        for model in ["cfc_ncp", "ltc"]:
            jobs.append(dict(model=model, seed=seed, folder=liquid_folder(model, seed),
                group="liquid_comparison", time_mode="measured", time_scale="seconds", validation_only=True))
    def time_variants(seed):
        for mode, scale in [("constant", "seconds"), ("measured", "train_mean"), ("constant", "train_mean")]:
            jobs.append(dict(model="cfc", seed=seed, folder=f"night_cfc_time_{mode}_{scale}_seed{seed}",
                group="time_ablation", time_mode=mode, time_scale=scale, validation_only=True))
    liquid(1)
    time_variants(1)
    for seed in [4, 5]:
        for model in ["lstm", "cfc"]:
            jobs.append(dict(model=model, seed=seed, folder=dense_folder(model, seed),
                group="seed_extension", time_mode="measured", time_scale="seconds", validation_only=False))
    for seed in [2, 3]:
        liquid(seed)
    for seed in [2, 3]:
        time_variants(seed)
    return jobs


def evaluation_models():
    # Every new checkpoint gets clean validation/reload verification; loss tests
    # use the same training seeds 1..3 for all four model families.
    entries = []
    for model in ["lstm", "cfc"]:
        for seed in range(1, 6):
            entries.append(dict(model=model, seed=seed, folder=dense_folder(model, seed), loss=seed <= 3))
    for job in plan():
        if job["group"] != "seed_extension":
            entries.append(dict(model=job["model"], seed=job["seed"], folder=job["folder"], loss=job["group"] == "liquid_comparison"))
    return entries


def inputs_for(config, amplitudes, timestamps):
    import numpy as np
    if config["model"] == "har_rnn_70_35":
        return amplitudes
    delta = np.zeros(timestamps.shape, dtype=np.float64)
    delta[:, 1:] = np.diff(timestamps, axis=1) / 1e6
    assert np.isfinite(delta).all() and (delta[:, 1:] > 0).all()
    delta = delta.astype(np.float32)[..., None]
    policy = config.get("time_input", {"mode": "measured", "scale": "seconds"})
    if policy["mode"] == "constant":
        delta[:, 1:] = policy["training_mean_seconds"]
    if policy["scale"] == "train_mean":
        delta /= policy["training_mean_seconds"]
    return {"amplitudes": amplitudes, "delta_seconds": delta}
