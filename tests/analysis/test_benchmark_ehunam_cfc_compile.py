import pytest

from src.analysis.benchmark_ehunam_cfc_compile import (
    _canonical_parameter_name,
    _restore_model_state,
    estimate_break_even_passes,
    summarize_timings,
)


def test_summarize_timings_reports_median_mean_and_spread() -> None:
    summary = summarize_timings([3.0, 1.0, 2.0])

    assert summary["elapsed_seconds_median"] == 2.0
    assert summary["elapsed_seconds_mean"] == 2.0
    assert summary["elapsed_seconds_std"] == 1.0
    assert summary["elapsed_seconds_runs"] == [3.0, 1.0, 2.0]


def test_summarize_timings_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        summarize_timings([])


def test_estimate_break_even_passes() -> None:
    assert estimate_break_even_passes(2.0, 12.0, 5.0, 4.0) == 10.0


def test_no_break_even_when_compiled_execution_is_not_faster() -> None:
    assert estimate_break_even_passes(2.0, 12.0, 4.0, 4.0) is None
    assert estimate_break_even_passes(2.0, 12.0, 3.0, 4.0) is None


def test_compile_parameter_prefix_is_removed() -> None:
    assert (
        _canonical_parameter_name(
            "temporal_model.cells.0._orig_mod.ff1.weight"
        )
        == "temporal_model.cells.0.ff1.weight"
    )


def test_compiled_submodule_state_can_be_restored() -> None:
    import torch
    from torch import nn

    original = nn.Sequential(nn.Linear(2, 3))
    initial_state = {
        name: value.detach().clone() for name, value in original.state_dict().items()
    }
    wrapped = nn.Sequential(nn.ModuleDict({"_orig_mod": original[0]}))
    with torch.no_grad():
        original[0].weight.add_(1.0)

    _restore_model_state(wrapped, initial_state)

    assert torch.equal(original[0].weight, initial_state["0.weight"])
