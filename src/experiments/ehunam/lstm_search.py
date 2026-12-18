"""Run the staged long-duration LSTM hyperparameter search for EHUNAM."""

import argparse
import json
from pathlib import Path
from statistics import mean, median, stdev
from typing import Any

from src.experiments.ehunam.run import run_loso


DEFAULT_SETTINGS_PATH = Path("configs/ehunam/lstm_search_16h_settings.json")
SEARCH_FIELDS = (
    "encoder_output_size",
    "hidden_size",
    "num_layers",
    "batch_size",
    "learning_rate",
    "temporal_dropout",
)


def _format_value(value: object) -> str:
    if isinstance(value, float):
        return f"{value:g}".replace(".", "p")
    return str(value)


def _candidate_name(settings: dict[str, Any]) -> str:
    labels = {
        "encoder_output_size": "out",
        "hidden_size": "h",
        "num_layers": "l",
        "batch_size": "b",
        "learning_rate": "lr",
        "temporal_dropout": "td",
    }
    return "_".join(
        f"{labels[field]}{_format_value(settings[field])}"
        for field in SEARCH_FIELDS
    )


def _metric(summary: dict[str, Any], name: str) -> float:
    return float(summary["models"]["lstm"][name])


def _parameter_count(summary: dict[str, Any]) -> int:
    folds = summary["models"]["lstm"]["folds"]
    return int(folds[0]["seed_summary"]["trainable_parameters"])


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def _record(
    candidate_settings: dict[str, Any],
    summary: dict[str, Any],
    results_dir: Path,
) -> dict[str, Any]:
    return {
        "name": _candidate_name(candidate_settings),
        "settings": {
            field: candidate_settings[field] for field in SEARCH_FIELDS
        },
        "test_f1_macro_mean": _metric(summary, "test_f1_macro_mean"),
        "test_f1_macro_std": _metric(summary, "test_f1_macro_std"),
        "test_accuracy_mean": _metric(summary, "test_accuracy_mean"),
        "test_loss_mean": _metric(summary, "test_loss_mean"),
        "trainable_parameters": _parameter_count(summary),
        "results_dir": str(results_dir),
    }


def _rank(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prefer Macro-F1, then stability, then the smaller model."""
    return sorted(
        records,
        key=lambda record: (
            float(record["test_f1_macro_mean"]),
            -float(record["test_f1_macro_std"]),
            -int(record["trainable_parameters"]),
        ),
        reverse=True,
    )


def _run_candidate(
    *,
    base_settings: dict[str, Any],
    candidate_settings: dict[str, Any],
    results_root: Path,
    test_subjects: tuple[str, ...],
    seeds: tuple[int, ...],
    phase: str,
    training_data_fraction: float,
) -> tuple[dict[str, Any], Path]:
    name = _candidate_name(candidate_settings)
    seed_label = "_".join(str(seed) for seed in seeds)
    results_dir = results_root / phase / f"{name}_seeds_{seed_label}"
    summary_path = results_dir / "loso_summary.json"
    resolved = {
        **base_settings,
        **candidate_settings,
        "results_dir": str(results_dir),
        "seeds": list(seeds),
        "training_data_fraction": training_data_fraction,
    }
    settings_path = (
        results_root
        / "resolved_settings"
        / f"{phase}_{name}_seeds_{seed_label}.json"
    )
    if settings_path.exists():
        existing = json.loads(settings_path.read_text(encoding="utf-8"))
        if existing != resolved:
            raise ValueError(f"Existing resolved settings differ: {settings_path}")
    else:
        _write_json(settings_path, resolved)

    if summary_path.exists():
        print(f"REUSE completed candidate: {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8")), results_dir

    print(
        f"RUN {phase}: {name}, seeds={seeds}, subjects={test_subjects}",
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
    """Run six adaptive stages and confirm the best screening candidates."""
    settings_path = Path(settings_path)
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    results_root = Path(settings["results_dir"])
    test_subjects = tuple(str(value) for value in settings["test_subjects"])
    screening_seed = int(settings["screening_seed"])
    confirmation_seeds = tuple(int(value) for value in settings["confirmation_seeds"])
    confirmation_top_k = int(settings["confirmation_top_k"])
    screening_fraction = float(settings["screening_training_data_fraction"])
    confirmation_fraction = float(settings["confirmation_training_data_fraction"])
    base_settings = dict(settings["base_model_settings"])
    current = {field: base_settings[field] for field in SEARCH_FIELDS}

    candidate_summaries: dict[str, dict[str, Any]] = {}
    candidate_records: dict[str, dict[str, Any]] = {}

    def screen(candidate: dict[str, Any]) -> dict[str, Any]:
        name = _candidate_name(candidate)
        if name not in candidate_summaries:
            summary, output = _run_candidate(
                base_settings=base_settings,
                candidate_settings=candidate,
                results_root=results_root,
                test_subjects=test_subjects,
                seeds=(screening_seed,),
                phase="screening",
                training_data_fraction=screening_fraction,
            )
            candidate_summaries[name] = summary
            candidate_records[name] = _record(candidate, summary, output)
        return candidate_records[name]

    stage_definitions = [
        ("encoder_output_size", settings["encoder_output_sizes"]),
        ("hidden_size", settings["hidden_sizes"]),
        ("num_layers", settings["num_layers_options"]),
        ("batch_size", settings["batch_sizes"]),
        ("learning_rate", settings["learning_rates"]),
        ("temporal_dropout", settings["temporal_dropouts"]),
    ]
    stage_results: list[dict[str, Any]] = []
    for stage_number, (field, values) in enumerate(stage_definitions, start=1):
        if field == "temporal_dropout" and int(current["num_layers"]) == 1:
            print(
                "SKIP temporal_dropout: it has no effect with one LSTM layer",
                flush=True,
            )
            stage_results.append(
                {
                    "field": field,
                    "skipped": True,
                    "reason": "num_layers_is_1",
                    "winner": dict(current),
                }
            )
            continue

        print(
            f"STAGE {stage_number}/{len(stage_definitions)}: {field}",
            flush=True,
        )
        records = []
        for value in values:
            candidate = dict(current)
            candidate[field] = value
            records.append(screen(candidate))
        ranked = _rank(records)
        winner = ranked[0]
        current = dict(winner["settings"])
        stage_results.append(
            {
                "field": field,
                "candidates": ranked,
                "winner": winner,
            }
        )
        _write_json(
            results_root / "lstm_search_progress.json",
            {
                "settings_path": str(settings_path),
                "completed_stages": stage_results,
                "current_settings": current,
                "screening_ranking": _rank(list(candidate_records.values())),
            },
        )

    finalists = _rank(list(candidate_records.values()))[:confirmation_top_k]
    print(
        "CONFIRM: " + ", ".join(str(record["name"]) for record in finalists),
        flush=True,
    )
    confirmed = []
    for finalist in finalists:
        candidate = dict(finalist["settings"])
        confirmation, output = _run_candidate(
            base_settings=base_settings,
            candidate_settings=candidate,
            results_root=results_root,
            test_subjects=test_subjects,
            seeds=confirmation_seeds,
            phase="confirmation",
            training_data_fraction=confirmation_fraction,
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
        "stages": stage_results,
        "screening_ranking": _rank(list(candidate_records.values())),
        "confirmed_ranking": confirmed_ranked,
        "winner": confirmed_ranked[0],
    }
    _write_json(results_root / "lstm_search_summary.json", result)
    print(f"LSTM SEARCH COMPLETE: winner={result['winner']['name']}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS_PATH)
    args = parser.parse_args()
    run_search(args.settings)


if __name__ == "__main__":
    main()
