"""Preserve WiMANS threshold semantics when displaying multi-label outputs."""
import numpy as np

LABELS = ['Abwesend', 'Ruhe', 'Gehen', 'Drehen', 'Springen', 'Winken',
          'Hinlegen', 'Aufheben', 'Hinsetzen', 'Aufstehen']
PREDICTED_LABELS = LABELS + ['Mehrere Aktivitäten']


def confusion_metrics(target, predicted):
    y = np.asarray(target, dtype=bool).reshape(-1, 9)
    p = np.asarray(predicted, dtype=bool).reshape(-1, 9)
    if y.shape != p.shape or np.any(y.sum(1) > 1):
        raise ValueError('Expected matching arrays, one activity or absence per true person')
    actual_present = y.any(1)
    pred_present = p.any(1)
    true_class = np.where(actual_present, y.argmax(1) + 1, 0)
    pred_class = np.where(pred_present, p.argmax(1) + 1, 0)
    pred_class[p.sum(1) > 1] = 10
    counts = np.zeros((10, 11), dtype=np.int64)
    np.add.at(counts, (true_class, pred_class), 1)
    presence = np.zeros((2, 2), dtype=np.int64)
    np.add.at(presence, (actual_present.astype(int), pred_present.astype(int)), 1)
    exact = (y == p).all(1)
    summary = {
        'person_positions': len(y), 'present_positions': int(actual_present.sum()),
        'absent_positions': int((~actual_present).sum()),
        'overall_accuracy': float(exact.mean()),
        'present_activity_accuracy': float(exact[actual_present].mean()),
        'absent_accuracy': float(exact[~actual_present].mean()),
        'presence_recall': float(pred_present[actual_present].mean()),
        'multiple_activity_predictions_percent': float(100 * (p.sum(1) > 1).mean()),
        'always_absent_accuracy': float((~actual_present).mean()),
    }
    assert np.trace(counts[:, :10]) == exact.sum()
    return counts, presence, summary
