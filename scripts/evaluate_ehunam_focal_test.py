"""Evaluate validation-selected Focal Loss checkpoints on outer test persons."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from src.analysis.evaluate_ehunam_test_confusions import evaluate_test_summary


def main():
    torch.set_num_threads(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    root = ROOT/'results/ehunam/runs/focal_loss_screen'
    output = ROOT/'results/ehunam/focal_loss_posthoc_test'
    output.mkdir(parents=True, exist_ok=True)
    report = dict(seed=1, checkpoint_selection='minimum validation loss of each training objective',
                  cross_entropy={}, gamma1={}, gamma2={})
    for fold in 'adf':
        source = ROOT/f'results/ehunam/lr_schedulers_posthoc_test/constant_{fold}_seed1.json'
        report['cross_entropy'][fold] = json.loads(source.read_text())
    for gamma in (1, 2):
        name = f'gamma{gamma}'
        for fold in 'adf':
            paths = list((root/name/f'fold_{fold}_seed1').glob('lstm_seed1_*_summary.json'))
            assert len(paths) == 1
            path = paths[0]
            summary = json.loads(path.read_text())
            assert summary['loss_name'] == 'focal' and summary['focal_gamma'] == gamma
            target = output/f'{name}_{fold}_seed1.json'
            digest = hashlib.sha256(Path(summary['checkpoint_path']).read_bytes()).hexdigest()
            if target.exists():
                record = json.loads(target.read_text())
                assert record['checkpoint_sha256'] == digest
            else:
                result, matrix, classes = evaluate_test_summary(path, device, batch_size=8)
                assert result['test_subject'] == fold
                record = dict(result, checkpoint_sha256=digest, gamma=gamma,
                    validation_macro_f1=summary['best_val_f1_macro'],
                    test_loss_definition='Cross-entropy from the shared evaluator; training checkpoint selected using focal validation loss',
                    confusion_matrix=matrix.tolist(), classes=classes)
                target.write_text(json.dumps(record, indent=2)+'\n')
            report[name][fold] = record
            print(name, fold, 'test Macro-F1', record['macro_f1'],
                  'accuracy', record['accuracy'], flush=True)
    report['means'] = {}
    for name in ('cross_entropy', 'gamma1', 'gamma2'):
        report['means'][name] = {k:float(np.mean([r[k] for r in report[name].values()]))
                                 for k in ('macro_f1', 'accuracy')}
    (output/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    text = ('# EHUNAM: Focal Loss, nachträgliche Testauswertung\n\n'
        'Seed1, A/D/F, originale Checkpoints mit minimalem Validierungsverlust '
        'der jeweiligen Verlustfunktion. Kein neues Training, keine nachträgliche '
        'Konfigurationsauswahl anhand von Testdaten. Die Cross-Entropy-Referenz '
        'stammt aus der bereits geprüften Lernraten-Testauswertung.\n\n'
        '| Verlustfunktion | Test A | Test D | Test F | Gleich gewichteter Mittelwert |\n'
        '|---|---:|---:|---:|---:|\n')
    for name in ('cross_entropy', 'gamma1', 'gamma2'):
        values = [report[name][f]['macro_f1'] for f in 'adf']
        text += f"| {name} | {values[0]:.4f} | {values[1]:.4f} | {values[2]:.4f} | {np.mean(values):.4f} |\n"
    text += ('\nDie bisherigen Zahlen 0,4401/0,5932/0,4540 usw. sind Validierungswerte. '
        'Die loss-Felder der gemeinsamen nachträglichen Auswertung enthalten '
        'Cross-Entropy, auch für mit Focal Loss trainierte Modelle; diese Verluste '
        'werden nicht mit den früheren Focal-Validierungsverlusten gleichgesetzt. '
        'Die Original-Checkpoint-Auswahl bleibt unverändert.\n\n'
        'Reproduktion: `.venv/bin/python -u scripts/evaluate_ehunam_focal_test.py`. '
        'Nur JSON und diese Dokumentation, keine CSVs oder Abbildungen.\n')
    (output/'README.md').write_text(text)
    print(text, flush=True)


if __name__ == '__main__':
    main()
