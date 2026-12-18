"""Adaptive weekend search for the EHUNAM LSTM sequence readout."""

from __future__ import annotations

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from typing import Any
import csv
import json

from src.experiments.config_runner import run_config
from src.experiments.ehunam.run import (
    DEFAULT_LOSO_MANIFEST_DIR,
    DEFAULT_LOSO_SUBJECTS,
    aggregate_loso_results,
    run_multiple_seeds,
)


DEFAULT_RESULTS_ROOT = Path(
    "results/ehunam/runs/weekend_lstm_aggregation_search"
)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def _base_settings() -> dict[str, Any]:
    return {
        "model_name": "lstm",
        "dataset_path": str(DEFAULT_LOSO_MANIFEST_DIR / "fold_test_f.csv"),
        "feature_representation": "amplitude",
        "training_data_fraction": 1.0,
        "batch_size": 8,
        "epochs": 100,
        "early_stopping_patience": 15,
        "evaluate_test": False,
        "seeds": [1, 2, 3],
        "length_bucketing": True,
        "length_bucket_size_multiplier": 10,
        "encoder_name": "mlp",
        "encoder_num_layers": 2,
        "encoder_hidden_size": 32,
        "encoder_output_size": 32,
        "encoder_dropout": 0.0,
        "encoder_activation": "gelu",
        "learning_rate": 0.001,
        "hidden_size": 39,
        "num_layers": 2,
        "temporal_dropout": 0.0,
        "activation": "lstm_internal",
        "lstm_aggregation": "last",
        "lstm_classifier_hidden_size": None,
        "lstm_classifier_dropout": 0.0,
        "weight_decay": 0.0,
        "lr_scheduler": "none",
        "lr_scheduler_factor": 0.5,
        "lr_scheduler_patience": 4,
        "min_learning_rate": 1e-5,
    }


def _score(result: dict[str, Any]) -> tuple[float, float]:
    return (
        float(result["best_val_f1_macro_mean"]),
        -float(result["best_val_loss_mean"]),
    )


def _record(name: str, settings: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "settings": settings,
        "best_val_f1_macro_mean": float(result["best_val_f1_macro_mean"]),
        "best_val_f1_macro_std": float(result["best_val_f1_macro_std"]),
        "best_val_loss_mean": float(result["best_val_loss_mean"]),
        "best_val_accuracy_mean": float(result["best_val_accuracy_mean"]),
        "best_checkpoint_train_accuracy_mean": float(
            result["best_checkpoint_train_accuracy_mean"]
        ),
        "trainable_parameters": int(result["trainable_parameters"]),
        "result": result,
    }


def _run_candidate(
    root: Path,
    stage: str,
    name: str,
    settings: dict[str, Any],
) -> dict[str, Any]:
    candidate_dir = root / stage / name
    marker = candidate_dir / "candidate_result.json"
    if marker.exists():
        print(f"REUSE {stage}/{name}", flush=True)
        return json.loads(marker.read_text(encoding="utf-8"))

    effective = deepcopy(settings)
    effective["results_dir"] = str(candidate_dir)
    settings_path = root / "settings" / f"{stage}__{name}.json"
    _write_json(settings_path, effective)
    print(f"\n{'=' * 72}\nRUN {stage}/{name}\n{'=' * 72}", flush=True)
    result = run_config(
        settings_path=settings_path,
        run_multiple_seeds=run_multiple_seeds,
        evaluate_test=False,
    )
    if "model_name" not in result:
        raise RuntimeError(f"Unexpected result for {stage}/{name}")
    record = _record(name, effective, result)  # type: ignore[arg-type]
    _write_json(marker, record)
    return record


def _same_candidate(left: dict[str, Any], right: dict[str, Any]) -> bool:
    keys = (
        "lstm_aggregation",
        "lstm_classifier_hidden_size",
        "lstm_classifier_dropout",
        "weight_decay",
        "lr_scheduler",
        "lr_scheduler_factor",
        "lr_scheduler_patience",
        "min_learning_rate",
    )
    return all(left.get(key) == right.get(key) for key in keys)


def _run_stage(
    root: Path,
    stage: str,
    candidates: list[tuple[str, dict[str, Any]]],
    incumbent: dict[str, Any] | None = None,
) -> dict[str, Any]:
    records = []
    if incumbent is not None:
        records.append(incumbent)
    seen: list[dict[str, Any]] = []
    if incumbent is not None:
        seen.append(incumbent["settings"])
    for name, settings in candidates:
        if any(_same_candidate(settings, previous) for previous in seen):
            continue
        records.append(_run_candidate(root, stage, name, settings))
        seen.append(settings)
    winner = max(records, key=lambda row: _score(row["result"]))
    summary = {
        "stage": stage,
        "selection_metric": (
            "mean validation macro-F1 over seeds 1-3; "
            "validation loss breaks ties"
        ),
        "candidates": [
            {
                key: row[key]
                for key in (
                    "name",
                    "best_val_f1_macro_mean",
                    "best_val_f1_macro_std",
                    "best_val_loss_mean",
                    "best_val_accuracy_mean",
                    "best_checkpoint_train_accuracy_mean",
                    "trainable_parameters",
                )
            }
            for row in records
        ],
        "winner": winner["name"],
        "winner_settings": winner["settings"],
    }
    _write_json(root / f"{stage}_summary.json", summary)
    print(
        f"WINNER {stage}: {winner['name']} | "
        f"val F1 {winner['best_val_f1_macro_mean']:.4f}",
        flush=True,
    )
    return winner


def _with(settings: dict[str, Any], **changes: Any) -> dict[str, Any]:
    updated = deepcopy(settings)
    updated.update(changes)
    updated.pop("results_dir", None)
    return updated


def _run_final_loso(root: Path, winner: dict[str, Any]) -> dict[str, Any]:
    final_root = root / "final_loso_seeds123"
    final_settings = deepcopy(winner["settings"])
    final_settings.pop("results_dir", None)
    final_settings["evaluate_test"] = True
    final_settings["seeds"] = [1, 2, 3]
    final_settings_path = root / "settings" / "final_selected_loso.json"
    _write_json(final_settings_path, final_settings)

    fold_results: dict[str, dict[str, Any]] = {}
    for subject in DEFAULT_LOSO_SUBJECTS:
        fold_dir = final_root / f"fold_test_{subject}"
        marker = fold_dir / "fold_result.json"
        if marker.exists():
            print(f"REUSE final fold {subject}", flush=True)
            fold_results[subject] = json.loads(marker.read_text(encoding="utf-8"))
            continue
        print(f"\n{'=' * 72}\nFINAL LOSO: {subject}\n{'=' * 72}", flush=True)
        result = run_config(
            settings_path=final_settings_path,
            run_multiple_seeds=run_multiple_seeds,
            dataset_path=DEFAULT_LOSO_MANIFEST_DIR / f"fold_test_{subject}.csv",
            results_dir=fold_dir,
            evaluate_test=True,
        )
        if "model_name" not in result:
            raise RuntimeError(f"Unexpected final result for fold {subject}")
        fold_results[subject] = result  # type: ignore[assignment]
        _write_json(marker, result)

    aggregate = aggregate_loso_results(fold_results)
    aggregate["settings_path"] = str(final_settings_path)
    aggregate["screening_winner"] = winner["name"]
    _write_json(final_root / "loso_summary.json", aggregate)

    rows = []
    for model_name, model_summary in aggregate["models"].items():
        for fold in model_summary["folds"]:
            rows.append(
                {
                    "model_name": model_name,
                    "test_subject": fold["test_subject"],
                    "test_f1_macro": fold["test_f1_macro"],
                    "test_accuracy": fold["test_accuracy"],
                    "test_loss": fold["test_loss"],
                    "validation_f1_macro": fold["validation_f1_macro"],
                    "best_epoch_median": fold["best_epoch_median"],
                }
            )
    with (final_root / "loso_folds.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return aggregate


def run_search(results_root: str | Path = DEFAULT_RESULTS_ROOT) -> dict[str, Any]:
    root = Path(results_root)
    root.mkdir(parents=True, exist_ok=True)
    base = _base_settings()

    stage1 = _run_stage(
        root,
        "01_aggregation",
        [
            ("last_linear", _with(base, lstm_aggregation="last", lstm_classifier_hidden_size=None)),
            ("last_mlp32", _with(base, lstm_aggregation="last", lstm_classifier_hidden_size=32)),
            ("attention_mlp32", _with(base, lstm_aggregation="attention", lstm_classifier_hidden_size=32)),
            ("last_attention_mlp32", _with(base, lstm_aggregation="last_attention", lstm_classifier_hidden_size=32)),
            (
                "full_summary_mlp32",
                _with(
                    base,
                    lstm_aggregation="last_attention_max_attention_std",
                    lstm_classifier_hidden_size=32,
                ),
            ),
        ],
    )

    stage2 = _run_stage(
        root,
        "02_classifier_size",
        [
            (
                f"hidden_{size if size is not None else 'linear'}",
                _with(stage1["settings"], lstm_classifier_hidden_size=size),
            )
            for size in (None, 16, 32, 64)
        ],
        incumbent=stage1,
    )

    if stage2["settings"].get("lstm_classifier_hidden_size") is None:
        stage3 = stage2
        _write_json(
            root / "03_classifier_dropout_summary.json",
            {"stage": "03_classifier_dropout", "skipped": "linear classifier"},
        )
    else:
        stage3 = _run_stage(
            root,
            "03_classifier_dropout",
            [
                (
                    f"dropout_{dropout:.1f}",
                    _with(stage2["settings"], lstm_classifier_dropout=dropout),
                )
                for dropout in (0.0, 0.1, 0.2)
            ],
            incumbent=stage2,
        )

    stage4 = _run_stage(
        root,
        "04_weight_decay",
        [
            (
                f"weight_decay_{weight_decay:g}",
                _with(stage3["settings"], weight_decay=weight_decay),
            )
            for weight_decay in (0.0, 1e-5, 1e-4, 1e-3)
        ],
        incumbent=stage3,
    )

    stage5 = _run_stage(
        root,
        "05_lr_scheduler",
        [
            ("fixed_lr", _with(stage4["settings"], lr_scheduler="none")),
            (
                "reduce_on_plateau",
                _with(
                    stage4["settings"],
                    lr_scheduler="reduce_on_plateau",
                    lr_scheduler_factor=0.5,
                    lr_scheduler_patience=4,
                    min_learning_rate=1e-5,
                ),
            ),
        ],
        incumbent=stage4,
    )

    final_loso = _run_final_loso(root, stage5)
    overall = {
        "selected_candidate": stage5["name"],
        "selected_settings": stage5["settings"],
        "final_loso": final_loso,
    }
    _write_json(root / "weekend_search_summary.json", overall)
    return overall


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default=str(DEFAULT_RESULTS_ROOT))
    args = parser.parse_args()
    run_search(args.results_root)


if __name__ == "__main__":
    main()
