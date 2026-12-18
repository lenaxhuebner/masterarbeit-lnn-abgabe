"""Run the staged EHUNAM CNN encoder search used for the long experiment."""

import argparse
import json
from pathlib import Path
from statistics import mean, median, stdev
from typing import Any

from src.experiments.ehunam.run import run_loso


DEFAULT_SETTINGS_PATH = Path("configs/ehunam/cnn_search_17h_settings.json")


def _candidate_name(
    channels: tuple[int, ...], kernel_size: int, pooled_subcarriers: int
) -> str:
    channel_label = "_".join(str(value) for value in channels)
    return f"c{channel_label}_k{kernel_size}_p{pooled_subcarriers}"


def _metric(summary: dict[str, Any], name: str) -> float:
    return float(summary["models"]["lstm"][name])


def _parameter_count(summary: dict[str, Any]) -> int:
    folds = summary["models"]["lstm"]["folds"]
    return int(folds[0]["seed_summary"]["trainable_parameters"])


def _candidate_record(
    channels: tuple[int, ...],
    kernel_size: int,
    pooled_subcarriers: int,
    summary: dict[str, Any],
    results_dir: Path,
) -> dict[str, Any]:
    return {
        "name": _candidate_name(channels, kernel_size, pooled_subcarriers),
        "channels": list(channels),
        "kernel_size": kernel_size,
        "pooled_subcarriers": pooled_subcarriers,
        "test_f1_macro_mean": _metric(summary, "test_f1_macro_mean"),
        "test_accuracy_mean": _metric(summary, "test_accuracy_mean"),
        "trainable_parameters": _parameter_count(summary),
        "results_dir": str(results_dir),
    }


def _rank(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prefer higher Macro-F1 and, for exact ties, fewer parameters."""
    return sorted(
        records,
        key=lambda record: (
            float(record["test_f1_macro_mean"]),
            -int(record["trainable_parameters"]),
        ),
        reverse=True,
    )


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def _run_candidate(
    *,
    base_settings: dict[str, Any],
    results_root: Path,
    test_subjects: tuple[str, ...],
    channels: tuple[int, ...],
    kernel_size: int,
    pooled_subcarriers: int,
    seeds: tuple[int, ...],
    phase: str,
) -> tuple[dict[str, Any], Path]:
    name = _candidate_name(channels, kernel_size, pooled_subcarriers)
    seed_label = "_".join(str(seed) for seed in seeds)
    results_dir = results_root / phase / f"{name}_seeds_{seed_label}"
    summary_path = results_dir / "loso_summary.json"
    settings = {
        **base_settings,
        "results_dir": str(results_dir),
        "seeds": list(seeds),
        "encoder_cnn_channels": list(channels),
        "encoder_cnn_kernel_size": kernel_size,
        "encoder_cnn_pooled_subcarriers": pooled_subcarriers,
    }
    settings_path = results_root / "resolved_settings" / (
        f"{phase}_{name}_seeds_{seed_label}.json"
    )
    if settings_path.exists():
        existing = json.loads(settings_path.read_text(encoding="utf-8"))
        if existing != settings:
            raise ValueError(f"Existing resolved settings differ: {settings_path}")
    else:
        _write_json(settings_path, settings)

    if summary_path.exists():
        print(f"REUSE completed candidate: {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8")), results_dir

    print(
        f"RUN {phase}: channels={channels}, kernel={kernel_size}, "
        f"pool={pooled_subcarriers}, seeds={seeds}",
        flush=True,
    )
    summary = run_loso(
        settings_path=settings_path,
        results_dir=results_dir,
        test_subjects=test_subjects,
    )
    return summary, results_dir


def _combined_confirmation(
    screening: dict[str, Any], confirmation: dict[str, Any]
) -> dict[str, float]:
    """Combine screening seed 1 and confirmation seeds 2/3 by subject."""
    fold_values: dict[str, dict[str, list[float]]] = {}
    for summary in (screening, confirmation):
        for fold in summary["models"]["lstm"]["folds"]:
            subject = str(fold["test_subject"])
            values = fold_values.setdefault(subject, {"f1": [], "accuracy": []})
            for run in fold["seed_summary"]["runs"]:
                values["f1"].append(float(run["test_f1_macro"]))
                values["accuracy"].append(float(run["test_accuracy"]))

    subject_f1 = [mean(values["f1"]) for values in fold_values.values()]
    subject_accuracy = [
        mean(values["accuracy"]) for values in fold_values.values()
    ]
    return {
        "test_f1_macro_mean": mean(subject_f1),
        "test_f1_macro_std": stdev(subject_f1) if len(subject_f1) > 1 else 0.0,
        "test_f1_macro_median": median(subject_f1),
        "test_accuracy_mean": mean(subject_accuracy),
    }


def run_search(settings_path: str | Path = DEFAULT_SETTINGS_PATH) -> dict[str, Any]:
    """Run all adaptive stages and store a resumable search summary."""
    settings_path = Path(settings_path)
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    results_root = Path(settings["results_dir"])
    test_subjects = tuple(str(value) for value in settings["test_subjects"])
    screening_seed = int(settings["screening_seed"])
    confirmation_seeds = tuple(int(value) for value in settings["confirmation_seeds"])
    top_k = int(settings["confirmation_top_k"])
    base_settings = dict(settings["base_model_settings"])
    default_kernel = int(settings["baseline_kernel_size"])
    default_pool = int(settings["baseline_pooled_subcarriers"])
    candidate_summaries: dict[str, dict[str, Any]] = {}
    candidate_records: dict[str, dict[str, Any]] = {}

    def screen(
        channels: tuple[int, ...], kernel_size: int, pool: int
    ) -> dict[str, Any]:
        name = _candidate_name(channels, kernel_size, pool)
        if name not in candidate_summaries:
            summary, output = _run_candidate(
                base_settings=base_settings,
                results_root=results_root,
                test_subjects=test_subjects,
                channels=channels,
                kernel_size=kernel_size,
                pooled_subcarriers=pool,
                seeds=(screening_seed,),
                phase="screening",
            )
            candidate_summaries[name] = summary
            candidate_records[name] = _candidate_record(
                channels, kernel_size, pool, summary, output
            )
        return candidate_records[name]

    print("STAGE 1/4: CNN depth and channels", flush=True)
    stage1 = []
    for candidate in settings["depth_channel_candidates"]:
        channels = tuple(int(value) for value in candidate["channels"])
        stage1.append(screen(channels, default_kernel, default_pool))
    stage1_ranked = _rank(stage1)
    stage1_winner = stage1_ranked[0]

    print("STAGE 2/4: kernel size", flush=True)
    winner_channels = tuple(int(value) for value in stage1_winner["channels"])
    stage2 = [
        screen(winner_channels, int(kernel), default_pool)
        for kernel in settings["kernel_sizes"]
    ]
    stage2_ranked = _rank(stage2)
    stage2_winner = stage2_ranked[0]

    print("STAGE 3/4: pooling resolution", flush=True)
    winner_kernel = int(stage2_winner["kernel_size"])
    stage3 = [
        screen(winner_channels, winner_kernel, int(pool))
        for pool in settings["pooled_subcarriers"]
    ]
    stage3_ranked = _rank(stage3)

    all_ranked = _rank(list(candidate_records.values()))
    finalists = all_ranked[:top_k]
    print(
        "STAGE 4/4: confirm "
        + ", ".join(str(candidate["name"]) for candidate in finalists),
        flush=True,
    )
    confirmed = []
    for finalist in finalists:
        channels = tuple(int(value) for value in finalist["channels"])
        kernel = int(finalist["kernel_size"])
        pool = int(finalist["pooled_subcarriers"])
        confirmation, output = _run_candidate(
            base_settings=base_settings,
            results_root=results_root,
            test_subjects=test_subjects,
            channels=channels,
            kernel_size=kernel,
            pooled_subcarriers=pool,
            seeds=confirmation_seeds,
            phase="confirmation",
        )
        combined = _combined_confirmation(
            candidate_summaries[str(finalist["name"])], confirmation
        )
        confirmed.append(
            {
                **finalist,
                "confirmation_results_dir": str(output),
                "combined_seeds": [screening_seed, *confirmation_seeds],
                **combined,
            }
        )
    confirmed_ranked = _rank(confirmed)

    result = {
        "settings_path": str(settings_path),
        "selection_metric": "test_f1_macro_mean_on_subjects_a_d_f",
        "test_subjects": list(test_subjects),
        "stage1_depth_channels": stage1_ranked,
        "stage1_winner": stage1_winner,
        "stage2_kernels": stage2_ranked,
        "stage2_winner": stage2_winner,
        "stage3_pooling": stage3_ranked,
        "screening_ranking": all_ranked,
        "confirmed_ranking": confirmed_ranked,
        "winner": confirmed_ranked[0],
    }
    _write_json(results_root / "cnn_search_summary.json", result)
    print(
        f"CNN SEARCH COMPLETE: winner={result['winner']['name']}", flush=True
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS_PATH)
    args = parser.parse_args()
    run_search(args.settings)


if __name__ == "__main__":
    main()
