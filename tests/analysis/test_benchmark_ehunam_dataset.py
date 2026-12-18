from src.analysis.benchmark_ehunam_dataset import (
    access_orders,
    select_benchmark_indices,
)


def test_benchmark_orders_use_identical_windows() -> None:
    selected = {
        "a.mat": [0, 1, 2],
        "b.mat": [3, 4, 5],
        "c.mat": [6, 7, 8],
    }

    orders = access_orders(selected, seed=42)

    assert sorted(orders["grouped_by_recording"]) == list(range(9))
    assert sorted(orders["fully_shuffled"]) == list(range(9))


def test_grouped_order_keeps_each_recording_contiguous() -> None:
    selected = {"a.mat": [0, 1], "b.mat": [2, 3], "c.mat": [4, 5]}
    index_to_file = {
        index: path for path, indices in selected.items() for index in indices
    }

    grouped = access_orders(selected, seed=7)["grouped_by_recording"]
    file_order = [index_to_file[index] for index in grouped]

    for path in selected:
        positions = [index for index, value in enumerate(file_order) if value == path]
        assert positions == list(range(min(positions), max(positions) + 1))


def test_subset_selection_is_reproducible_and_split_specific() -> None:
    rows = [
        {"split": "train", "relative_path": "a.mat"},
        {"split": "train", "relative_path": "a.mat"},
        {"split": "train", "relative_path": "b.mat"},
        {"split": "test", "relative_path": "c.mat"},
    ]

    first = select_benchmark_indices(
        rows, split="train", max_files=2, windows_per_file=1, seed=3
    )
    second = select_benchmark_indices(
        rows, split="train", max_files=2, windows_per_file=1, seed=3
    )

    assert first == second
    assert set(first) == {"a.mat", "b.mat"}
    assert all(len(indices) == 1 for indices in first.values())
