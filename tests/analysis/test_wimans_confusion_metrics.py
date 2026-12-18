import numpy as np
from src.analysis.wimans_confusion_metrics import confusion_metrics


def test_confusion_keeps_absence_and_multilabel_errors():
    y = np.zeros((4, 9), dtype=bool)
    y[1, 0] = True
    y[2, 1] = True
    y[3, 2] = True
    p = y.copy()
    p[1] = False
    p[2, 2] = True
    counts, presence, metrics = confusion_metrics(y, p)
    assert counts[0, 0] == 1
    assert counts[1, 0] == 1
    assert counts[2, 10] == 1
    assert counts[3, 3] == 1
    assert counts.sum() == 4
    assert presence.tolist() == [[1, 0], [1, 2]]
    assert metrics['overall_accuracy'] == .5
    assert metrics['present_activity_accuracy'] == 1 / 3
