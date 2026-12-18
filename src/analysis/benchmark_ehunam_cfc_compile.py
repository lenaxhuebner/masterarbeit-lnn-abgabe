"""Benchmark eager and ``torch.compile`` CfC training on identical batches."""

import argparse
import copy
import json
import time
from pathlib import Path
from statistics import mean, median, stdev
from typing import Any

import numpy as np
import torch
from torch import nn

from src.analysis.benchmark_ehunam_cfc_bucketing import (
    build_benchmark_model,
    length_bucket_batches,
    padding_fraction,
)
from src.data.ehunam.dataset import collate_ehunam_windows
from src.experiments.ehunam.run import (
    DEFAULT_DATASET_PATH,
    load_ehunam_experiment_dataset,
)


DEFAULT_OUTPUT_PATH = Path("results/ehunam/benchmarks/cfc_torch_compile.json")


TensorBatch = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]


def summarize_timings(values: list[float]) -> dict[str, float | list[float]]:
    """Summarize repeated elapsed-time measurements."""
    if not values:
        raise ValueError("values must not be empty")
    return {
        "elapsed_seconds_median": median(values),
        "elapsed_seconds_mean": mean(values),
        "elapsed_seconds_std": stdev(values) if len(values) > 1 else 0.0,
        "elapsed_seconds_runs": values,
    }


def estimate_break_even_passes(
    eager_warmup: float,
    compiled_warmup: float,
    eager_steady: float,
    compiled_steady: float,
) -> float | None:
    """Estimate how many passes amortize additional compilation overhead."""
    saving = eager_steady - compiled_steady
    if saving <= 0:
        return None
    additional_warmup = max(0.0, compiled_warmup - eager_warmup)
    return additional_warmup / saving


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _prepare_batches(
    manifest_path: str | Path,
    *,
    sample_count: int,
    batch_size: int,
    benchmark_batch_count: int,
    bucket_size_multiplier: int,
    seed: int,
    device: torch.device,
) -> tuple[list[TensorBatch], float]:
    bundle = load_ehunam_experiment_dataset(manifest_path, seed)
    candidates = np.asarray(bundle.train_indices, dtype=int)
    rng = np.random.default_rng(seed)
    selected = rng.choice(
        candidates, size=min(sample_count, candidates.size), replace=False
    ).tolist()
    lengths = {
        index: int(bundle.dataset.rows[index]["frame_count"])  # type: ignore[attr-defined]
        for index in selected
    }
    batches = length_bucket_batches(
        selected,
        lengths,
        batch_size,
        seed,
        bucket_size_multiplier,
    )[:benchmark_batch_count]
    if not batches:
        raise ValueError("No benchmark batches were created")

    prepared: list[TensorBatch] = []
    for indices in batches:
        batch = collate_ehunam_windows(
            [bundle.dataset[index] for index in indices]
        )
        prepared.append(
            (
                batch["signals"].to(device),  # type: ignore[union-attr]
                batch["delta_times"].to(device),  # type: ignore[union-attr]
                batch["length"].to(device),  # type: ignore[union-attr]
                batch["label"].to(device),  # type: ignore[union-attr]
            )
        )
    return prepared, padding_fraction(batches, lengths)


def _new_optimizer(model: nn.Module) -> torch.optim.Optimizer:
    return torch.optim.Adam(model.parameters(), lr=7e-4)


def _canonical_parameter_name(name: str) -> str:
    """Remove prefixes inserted by torch.compile wrappers."""
    return name.replace("._orig_mod.", ".").removeprefix("_orig_mod.")


def _restore_model_state(
    model: nn.Module, initial_state: dict[str, torch.Tensor]
) -> None:
    """Restore weights even when compiled submodules prefix their state keys."""
    restored_state = {
        name: initial_state[_canonical_parameter_name(name)]
        for name in model.state_dict()
    }
    model.load_state_dict(restored_state)


def _compile_model(
    model: nn.Module,
    *,
    scope: str,
    backend: str,
    mode: str,
    dynamic: bool,
) -> nn.Module:
    if scope == "model":
        return torch.compile(
            model, backend=backend, mode=mode, dynamic=dynamic
        )
    if scope != "cells":
        raise ValueError("compile_scope must be 'cells' or 'model'")

    temporal_model = getattr(model, "temporal_model", None)
    cells = getattr(temporal_model, "cells", None)
    if not isinstance(cells, nn.ModuleList):
        raise TypeError("Expected an encoder-temporal model with CfC cells")
    for index, cell in enumerate(cells):
        cells[index] = torch.compile(
            cell, backend=backend, mode=mode, dynamic=dynamic
        )
    return model


def _training_pass(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batches: list[TensorBatch],
    device: torch.device,
    *,
    capture_first_step: bool = False,
    gradient_model: nn.Module | None = None,
) -> tuple[float, torch.Tensor | None, dict[str, torch.Tensor] | None]:
    loss_fn = nn.CrossEntropyLoss()
    first_logits = None
    first_gradients = None
    _synchronize(device)
    start = time.perf_counter()
    for batch_index, (signals, delta_times, lengths, labels) in enumerate(batches):
        optimizer.zero_grad(set_to_none=True)
        logits = model(signals, delta_times, lengths)
        loss = loss_fn(logits, labels)
        loss.backward()
        if capture_first_step and batch_index == 0:
            first_logits = logits.detach().clone()
            parameter_source = gradient_model or model
            first_gradients = {
                _canonical_parameter_name(name): parameter.grad.detach().clone()
                for name, parameter in parameter_source.named_parameters()
                if parameter.grad is not None
            }
        optimizer.step()
    _synchronize(device)
    return time.perf_counter() - start, first_logits, first_gradients


def _max_tensor_difference(
    left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]
) -> float:
    if left.keys() != right.keys():
        raise RuntimeError("Eager and compiled parameter names differ")
    return max(
        (left[name] - right[name]).abs().max().item() for name in left
    )


def run_benchmark(
    manifest_path: str | Path = DEFAULT_DATASET_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    *,
    sample_count: int = 96,
    batch_size: int = 8,
    benchmark_batch_count: int = 4,
    bucket_size_multiplier: int = 10,
    repeats: int = 3,
    seed: int = 42,
    compile_backend: str = "inductor",
    compile_mode: str = "default",
    compile_scope: str = "cells",
    dynamic: bool = True,
) -> dict[str, Any]:
    """Compare steady-state eager and compiled CfC training.

    The first pass is reported separately because the compiled variant performs
    graph capture and code generation there. Timed passes reuse those graphs.
    """
    if sample_count < batch_size:
        raise ValueError("sample_count must be at least batch_size")
    if benchmark_batch_count < 1:
        raise ValueError("benchmark_batch_count must be positive")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    if not hasattr(torch, "compile"):
        raise RuntimeError("This PyTorch installation does not provide torch.compile")

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batches, padded_fraction = _prepare_batches(
        manifest_path,
        sample_count=sample_count,
        batch_size=batch_size,
        benchmark_batch_count=benchmark_batch_count,
        bucket_size_multiplier=bucket_size_multiplier,
        seed=seed,
        device=device,
    )

    template = build_benchmark_model()
    initial_state = copy.deepcopy(template.state_dict())
    del template

    eager_model = build_benchmark_model().to(device)
    eager_model.load_state_dict(initial_state)
    eager_model.train()

    compiled_base_model = build_benchmark_model().to(device)
    compiled_base_model.load_state_dict(initial_state)
    compiled_base_model.train()
    compiled_model = _compile_model(
        compiled_base_model,
        scope=compile_scope,
        backend=compile_backend,
        mode=compile_mode,
        dynamic=dynamic,
    )

    eager_warmup, eager_logits, eager_gradients = _training_pass(
        eager_model,
        _new_optimizer(eager_model),
        batches,
        device,
        capture_first_step=True,
    )
    compiled_warmup, compiled_logits, compiled_gradients = _training_pass(
        compiled_model,
        _new_optimizer(compiled_base_model),
        batches,
        device,
        capture_first_step=True,
        gradient_model=compiled_base_model,
    )
    assert eager_logits is not None and compiled_logits is not None
    assert eager_gradients is not None and compiled_gradients is not None

    logits_max_abs_difference = (
        eager_logits - compiled_logits
    ).abs().max().item()
    gradients_max_abs_difference = _max_tensor_difference(
        eager_gradients, compiled_gradients
    )
    numerically_close = torch.allclose(
        eager_logits, compiled_logits, rtol=1e-4, atol=1e-5
    ) and all(
        torch.allclose(
            eager_gradients[name],
            compiled_gradients[name],
            rtol=1e-4,
            atol=1e-5,
        )
        for name in eager_gradients
    )

    timings: dict[str, list[float]] = {"eager": [], "compiled": []}
    for repeat_index in range(repeats):
        order = ("eager", "compiled") if repeat_index % 2 == 0 else (
            "compiled",
            "eager",
        )
        for name in order:
            if name == "eager":
                _restore_model_state(eager_model, initial_state)
                model = eager_model
                optimizer = _new_optimizer(eager_model)
            else:
                _restore_model_state(compiled_base_model, initial_state)
                model = compiled_model
                optimizer = _new_optimizer(compiled_base_model)
            elapsed, _, _ = _training_pass(
                model, optimizer, batches, device
            )
            timings[name].append(elapsed)

    measurements = {
        name: summarize_timings(values) for name, values in timings.items()
    }
    eager_median = float(measurements["eager"]["elapsed_seconds_median"])
    compiled_median = float(
        measurements["compiled"]["elapsed_seconds_median"]
    )
    result: dict[str, Any] = {
        "manifest_path": str(manifest_path),
        "device": str(device),
        "torch_version": torch.__version__,
        "sample_count_benchmarked": sum(
            int(labels.numel()) for _, _, _, labels in batches
        ),
        "batch_size": batch_size,
        "benchmark_batch_count": len(batches),
        "bucket_size_multiplier": bucket_size_multiplier,
        "padding_fraction": padded_fraction,
        "repeats": repeats,
        "seed": seed,
        "compile": {
            "scope": compile_scope,
            "backend": compile_backend,
            "mode": compile_mode,
            "dynamic": dynamic,
        },
        "warmup_seconds": {
            "eager": eager_warmup,
            "compiled": compiled_warmup,
        },
        "correctness": {
            "numerically_close": numerically_close,
            "logits_max_abs_difference": logits_max_abs_difference,
            "gradients_max_abs_difference": gradients_max_abs_difference,
            "rtol": 1e-4,
            "atol": 1e-5,
        },
        "measurements": measurements,
        "steady_state_speedup": eager_median / compiled_median,
        "estimated_break_even_passes": estimate_break_even_passes(
            eager_warmup,
            compiled_warmup,
            eager_median,
            compiled_median,
        ),
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--sample-count", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--benchmark-batch-count", type=int, default=4)
    parser.add_argument("--bucket-size-multiplier", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compile-backend", default="inductor")
    parser.add_argument("--compile-mode", default="default")
    parser.add_argument(
        "--compile-scope", choices=("cells", "model"), default="cells"
    )
    parser.add_argument(
        "--dynamic",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()
    result = run_benchmark(
        args.manifest,
        args.output,
        sample_count=args.sample_count,
        batch_size=args.batch_size,
        benchmark_batch_count=args.benchmark_batch_count,
        bucket_size_multiplier=args.bucket_size_multiplier,
        repeats=args.repeats,
        seed=args.seed,
        compile_backend=args.compile_backend,
        compile_mode=args.compile_mode,
        compile_scope=args.compile_scope,
        dynamic=args.dynamic,
    )
    eager = result["measurements"]["eager"]["elapsed_seconds_median"]
    compiled = result["measurements"]["compiled"]["elapsed_seconds_median"]
    print(f"eager:    {eager:.3f} s")
    print(f"compiled: {compiled:.3f} s")
    print(f"steady-state speedup: {result['steady_state_speedup']:.3f}x")
    print(f"compiled warm-up: {result['warmup_seconds']['compiled']:.3f} s")
    print(f"numerically close: {result['correctness']['numerically_close']}")
    print(f"Saved benchmark to: {args.output}")


if __name__ == "__main__":
    main()
