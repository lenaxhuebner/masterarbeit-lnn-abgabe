#!/usr/bin/env python3
"""Run a resumable validation-only LSTM search for GJWiFi E1."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.gjwifi.splitting import assign_train_validation, read_rows, write_fold
from src.experiments.validation_search import (
    summarize_validation_trial,
    validation_score,
    write_validation_leaderboard,
)


DEFAULT_SPEC = Path("configs/gjwifi/e1_mlp_lstm_validation_search_3h.json")
SEARCH_PARAMETER_FIELDS = (
    "learning_rate", "hidden_size", "num_layers", "batch_size",
    "encoder_dropout", "temporal_dropout", "weight_decay",
)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _summary_path(run_dir: Path) -> Path | None:
    paths = sorted(run_dir.glob("lstm_seeds_*_summary.json"))
    for path in reversed(paths):
        summary = _load_json(path)
        if summary.get("evaluate_test") is False:
            return path
    return None


def _write_trial_config(
    base: dict[str, Any], trial: dict[str, Any], path: Path, results_dir: Path
) -> None:
    settings = dict(base)
    settings.update({key: value for key, value in trial.items() if key != "name"})
    settings.update(
        {
            "results_dir": str(results_dir),
            "epochs": 100,
            "early_stopping_patience": 15,
            "evaluate_test": False,
            "seeds": [1],
            "lr_scheduler": "none",
            "encoder_name": "mlp",
            "encoder_hidden_size": 64,
            "encoder_output_size": 32,
            "encoder_num_layers": 2,
            "encoder_activation": "gelu",
            "loss_name": "cross_entropy",
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


def _prepare_manifests(spec: dict[str, Any]) -> dict[int, Path]:
    rows = [
        row for row in read_rows(spec["source_manifest"])
        if int(row["environment"]) == 1
    ]
    if sorted({int(row["subject"]) for row in rows}) != list(range(1, 11)):
        raise ValueError("Expected GJWiFi E1 subjects 1 through 10")
    seeds = [int(spec["screen_split_seed"])] + [
        int(value) for value in spec["confirmation_split_seeds"]
    ]
    root = Path(spec["manifest_root"])
    manifests = {}
    for seed in seeds:
        path = root / f"split_seed_{seed}.csv"
        assigned = assign_train_validation(rows, validation_fraction=0.2, seed=seed)
        manifests[seed] = write_fold(assigned, path)
    return manifests


def _run_trial(config_path: Path, manifest: Path, run_dir: Path) -> dict[str, Any]:
    existing = _summary_path(run_dir)
    if existing is None:
        run_dir.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            "-u",
            "-m",
            "src.experiments.gjwifi.run",
            str(config_path),
            "--dataset",
            str(manifest),
            "--results-dir",
            str(run_dir),
            "--no-test",
        ]
        print("Running:", " ".join(command), flush=True)
        subprocess.run(command, check=True)
        existing = _summary_path(run_dir)
    else:
        print(f"Skipping completed run: {run_dir}", flush=True)
    if existing is None:
        raise RuntimeError(f"No validation-only summary produced in {run_dir}")
    return _load_json(existing)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--generate-only", action="store_true")
    args = parser.parse_args()

    spec = _load_json(args.spec)
    base = _load_json(Path(spec["base_settings"]))
    results_root = Path(spec["results_root"])
    config_root = args.spec.parent / "generated" / args.spec.stem
    manifests = _prepare_manifests(spec)
    trials = list(spec["trials"])

    for trial in trials:
        config_path = config_root / f"{trial['name']}.json"
        _write_trial_config(base, trial, config_path, results_root / trial["name"])
    print(f"Prepared {len(trials)} trial configurations in {config_root}", flush=True)
    if args.generate_only:
        return

    screen_seed = int(spec["screen_split_seed"])
    screen_rows: list[dict[str, Any]] = []
    screen_summaries: dict[str, dict[str, Any]] = {}
    for trial in trials:
        name = str(trial["name"])
        run_dir = results_root / "screen" / name / f"split_seed_{screen_seed}"
        summary = _run_trial(
            config_root / f"{name}.json",
            manifests[screen_seed],
            run_dir,
        )
        screen_summaries[name] = summary
        screen_rows.append(summarize_validation_trial(trial, [screen_seed], [summary]))
        write_validation_leaderboard(
            screen_rows, results_root, "screen_leaderboard",
            parameter_fields=SEARCH_PARAMETER_FIELDS,
        )

    ranked_trials = sorted(
        trials,
        key=lambda trial: validation_score(screen_summaries[str(trial["name"])]),
        reverse=True,
    )
    finalists = ranked_trials[: int(spec["top_k"])]
    confirmation_seeds = [int(value) for value in spec["confirmation_split_seeds"]]
    final_rows: list[dict[str, Any]] = []
    for trial in finalists:
        name = str(trial["name"])
        split_seeds = [screen_seed]
        summaries = [screen_summaries[name]]
        for split_seed in confirmation_seeds:
            run_dir = (
                results_root / "confirmation" / name / f"split_seed_{split_seed}"
            )
            summaries.append(
                _run_trial(
                    config_root / f"{name}.json",
                    manifests[split_seed],
                    run_dir,
                )
            )
            split_seeds.append(split_seed)
        final_rows.append(summarize_validation_trial(trial, split_seeds, summaries))
        write_validation_leaderboard(
            final_rows, results_root, "final_leaderboard",
            parameter_fields=SEARCH_PARAMETER_FIELDS,
        )

    winner = max(final_rows, key=lambda row: float(row["mean_val_f1_macro"]))
    print("\nValidation-only search complete", flush=True)
    print(json.dumps(winner, indent=2), flush=True)


if __name__ == "__main__":
    main()
