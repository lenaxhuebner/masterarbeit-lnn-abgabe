"""Evaluate unchanged Fold-F weight-decay checkpoints on the held-out person."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.evaluate_ehunam_aggregation_test as evaluation


def finalize():
    import numpy as np
    output = ROOT / 'results/ehunam/weight_decay_posthoc_test_f'
    report = json.loads((output / 'summary.json').read_text())
    for name, metrics in report['variants'].items():
        runs = [json.loads((output / f'{name}_seed{seed}.json').read_text())
                for seed in (1, 2, 3)]
        originals = [json.loads(Path(run['summary_path']).read_text()) for run in runs]
        metrics['test_loss_mean'] = float(np.mean([run['loss'] for run in runs]))
        metrics['validation_loss_mean'] = float(np.mean([run['best_val_loss'] for run in originals]))
        metrics['selected_checkpoint_train_accuracy_mean'] = float(np.mean(
            [run['best_checkpoint_train_accuracy'] for run in originals]))
    (output / 'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    text = ('# EHUNAM: Weight Decay, nachträgliche Testauswertung auf F\n\n'
        'Vier Weight-Decay-Werte × drei Seeds, unveränderte Checkpoints mit minimalem '
        'Validierungsverlust, jeweils 2.854 Testfenster von Person F. Erweiterte '
        'Aggregation und linearer Kopf, 33.650 Parameter. Keine neue Optimierung. '
        'Die ursprüngliche Konfigurationsauswahl beruht weiterhin auf Validierung. '
        'Die Referenz ohne Weight Decay ist anhand der Checkpoint-Prüfsummen aus '
        'der vorherigen Testauswertung wiederverwendet.\n\n'
        '| Variante | Test-Macro-F1 (Mittel ± Stichproben-SD) | Testverlust | Trainings-Accuracy des ausgewählten Checkpoints |\n'
        '|---|---:|---:|---:|\n')
    for name, m in report['variants'].items():
        text += (f"| {name} | {m['test_macro_f1_mean']:.4f} ± {m['test_macro_f1_std']:.4f} "
                 f"| {m['test_loss_mean']:.4f} | {m['selected_checkpoint_train_accuracy_mean']:.4f} |\n")
    text += ('\nDie Trainings-Accuracy wurde im ursprünglichen Lauf erneut mit dem '
        'ausgewählten Checkpoint auf Trainingsdaten ermittelt. Keine Testwerte '
        'steuern die Laufdauer oder nachträglich die Wahl von Weight Decay. '
        'Es werden ausschließlich JSON und diese Dokumentation unter results/ geschrieben.\n\n'
        'Reproduktion: `.venv/bin/python -u scripts/evaluate_ehunam_weight_decay_test.py`.\n')
    (output / 'README.md').write_text(text)


if __name__ == '__main__':
    base = evaluation.BASE
    previous = evaluation.OUTPUT
    output = ROOT / 'results/ehunam/weight_decay_posthoc_test_f'
    output.mkdir(parents=True, exist_ok=True)
    for seed in (1, 2, 3):
        source = previous / f'full_summary_linear_seed{seed}.json'
        record = json.loads(source.read_text())
        record.update(variant='weight_decay_0', reused_from=str(source))
        (output / f'weight_decay_0_seed{seed}.json').write_text(json.dumps(record, indent=2)+'\n')
    evaluation.OUTPUT = output
    evaluation.VARIANTS = {
        'weight_decay_0': base / '02_classifier_size/hidden_linear',
        'weight_decay_1e-05': base / '04_weight_decay/weight_decay_1e-05',
        'weight_decay_0.0001': base / '04_weight_decay/weight_decay_0.0001',
        'weight_decay_0.001': base / '04_weight_decay/weight_decay_0.001',
    }
    evaluation.main()
    finalize()
