import numpy as np
import pytest

from src.analysis.evaluate_ehunam_validation_errors import (
    confusion_matrix,
    metrics_from_confusion,
)


def test_confusion_matrix_uses_true_rows_and_predicted_columns() -> None:
    labels = np.asarray([0, 0, 1, 1, 2])
    predictions = np.asarray([0, 1, 1, 2, 2])

    matrix = confusion_matrix(labels, predictions, num_classes=3)

    np.testing.assert_array_equal(
        matrix,
        np.asarray(
            [
                [1, 1, 0],
                [0, 1, 1],
                [0, 0, 1],
            ]
        ),
    )


def test_metrics_from_confusion_calculates_per_class_scores() -> None:
    matrix = np.asarray(
        [
            [2, 0],
            [1, 1],
        ]
    )

    result = metrics_from_confusion(matrix, ["A", "B"])

    assert result["accuracy"] == pytest.approx(0.75)
    assert result["macro_f1"] == pytest.approx((0.8 + 2.0 / 3.0) / 2.0)
    assert result["per_class"][0] == {
        "class_index": 0,
        "activity": "A",
        "precision": pytest.approx(2.0 / 3.0),
        "recall": 1.0,
        "f1": pytest.approx(0.8),
        "support": 2,
        "predicted_count": 3,
    }
    assert result["per_class"][1]["support"] == 2


def test_confusion_matrix_rejects_invalid_class_indices() -> None:
    with pytest.raises(ValueError, match="invalid class"):
        confusion_matrix(
            np.asarray([0, 2]),
            np.asarray([0, 1]),
            num_classes=2,
        )
