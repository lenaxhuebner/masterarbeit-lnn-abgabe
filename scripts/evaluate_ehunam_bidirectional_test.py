"""Evaluate archived bidirectional LSTM screening checkpoints on outer tests."""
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
    runs = ROOT / 'results/ehunam/runs/bidirectional_lstm_screen'
    output = ROOT / 'results/ehunam/bidirectional_posthoc_test'
    output.mkdir(parents=True, exist_ok=True)
    report = dict(checkpoint_selection='minimum validation loss', seed=1,
                  unidirectional={}, bidirectional23={})
    for fold in 'adf':
        source = ROOT / f'results/ehunam/lr_schedulers_posthoc_test/constant_{fold}_seed1.json'
        report['unidirectional'][fold] = json.loads(source.read_text())
    jobs = [(fold, 'hidden23_parameter_matched', 'bidirectional23') for fold in 'adf']
    jobs.append(('f', 'hidden39_equal_width', 'bidirectional39'))
    for fold, folder, name in jobs:
        paths = list((runs/f'fold_{fold}_seed1'/folder).glob('lstm_seed1_*_summary.json'))
        assert len(paths) == 1
        path = paths[0]
        summary = json.loads(path.read_text())
        target = output/f'{name}_{fold}_seed1.json'
        digest = hashlib.sha256(Path(summary['checkpoint_path']).read_bytes()).hexdigest()
        if target.exists():
            record = json.loads(target.read_text())
            assert record['checkpoint_sha256'] == digest
        else:
            result, matrix, classes = evaluate_test_summary(path, device, batch_size=8)
            assert result['test_subject'] == fold
            record = dict(result, validation_macro_f1=summary['best_val_f1_macro'],
                checkpoint_sha256=digest, trainable_parameters=summary['trainable_parameters'],
                confusion_matrix=matrix.tolist(), classes=classes)
            target.write_text(json.dumps(record, indent=2)+'\n')
        report.setdefault(name, {})[fold] = record
        print(name, fold, 'test Macro-F1', record['macro_f1'],
              'accuracy', record['accuracy'], flush=True)
    for name in ('unidirectional', 'bidirectional23'):
        report[name+'_mean'] = {k:float(np.mean([r[k] for r in report[name].values()]))
                               for k in ('macro_f1', 'accuracy', 'loss')}
    (output/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    text = ('# EHUNAM: bidirektionales LSTM, nachträgliche Testauswertung\n\n'
        'Seed1, unveränderte Checkpoints mit minimalem Validierungsverlust. '
        'H23 pro Richtung auf Testpersonen A, D und F; H39 pro Richtung zusätzlich auf F. '
        'Unidirektionale Referenz aus der zuvor geprüften Lernratenauswertung. '
        'Kein erneutes Training und keine neue Auswahl anhand der Testwerte.\n\n'
        '| Modell | Test A | Test D | Test F | Gleich gewichteter Mittelwert |\n'
        '|---|---:|---:|---:|---:|\n')
    for name in ('unidirectional', 'bidirectional23'):
        values = [report[name][f]['macro_f1'] for f in 'adf']
        text += f"| {name} | {values[0]:.4f} | {values[1]:.4f} | {values[2]:.4f} | {np.mean(values):.4f} |\n"
    text += f"\nBidirektional H39, Test F: {report['bidirectional39']['f']['macro_f1']:.4f} Macro-F1.\n"
    text += ('\nDie ursprünglichen Tabellenwerte 0,4401/0,5932/0,4540 und '
        '0,3157/0,5573/0,4642 sind Validierungswerte. Sie werden nicht als Testwerte '
        'umbenannt. Diese ergänzende Auswertung bezieht sich nur auf die angegebenen '
        'Personen und Seed1.\n\nReproduktion: '
        '`.venv/bin/python -u scripts/evaluate_ehunam_bidirectional_test.py`.\n')
    (output/'README.md').write_text(text)
    print(text, flush=True)


if __name__ == '__main__':
    main()
