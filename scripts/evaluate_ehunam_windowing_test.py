"""Evaluate original window-length and overlap checkpoints on outer tests."""
from pathlib import Path
import csv
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from src.analysis.evaluate_ehunam_test_confusions import evaluate_test_summary

RUNS = ROOT/'results/ehunam/runs'
OUTPUT = ROOT/'results/ehunam/windowing_posthoc_test'
VARIANTS = {
    '0p5s_overlap0': ('window_length_screen/window_0p5s', .5, 0),
    '1s_overlap0': ('lr_scheduler_screen', 1, 0),
    '2s_overlap0': ('window_length_screen/window_2s', 2, 0),
    '1s_overlap30': ('window_overlap_screen/window_1s_stride_0p7s', 1, 30),
    '1s_overlap50': ('window_overlap_screen/window_1s_stride_0p5s', 1, 50),
    '2s_overlap50': ('window_overlap_screen/window_2s_stride_1s', 2, 50),
}


def groups(path):
    with Path(path).open() as handle:
        rows = list(csv.DictReader(handle))
    result = {}
    for row in rows:
        key, value = row['recording_group_id'], row['split']
        assert key not in result or result[key] == value
        result[key] = value
    return result


def main():
    torch.set_num_threads(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = dict(seed=1, checkpoint_selection='minimum validation loss', variants={})
    references = {}
    reference_groups = {}
    for fold in 'adf':
        paths = list((RUNS/'lr_scheduler_screen'/f'fold_{fold}_seed1/plateau_moderate').glob('lstm_seed1_*_summary.json'))
        assert len(paths) == 1
        references[fold] = paths[0]
        reference_groups[fold] = groups(json.loads(paths[0].read_text())['dataset_path'])
    for name, (folder, duration, overlap) in VARIANTS.items():
        records = []
        total_seconds = 0
        for fold in 'adf':
            paths = ([references[fold]] if name == '1s_overlap0' else
                     list((RUNS/folder/f'fold_{fold}_seed1').glob('lstm_seed1_*_summary.json')))
            assert len(paths) == 1
            path = paths[0]
            summary = json.loads(path.read_text())
            current_groups = groups(summary['dataset_path'])
            assert all(reference_groups[fold][group] == split for group, split in current_groups.items())
            with path.with_name(summary['run_id']+'_history.csv').open() as handle:
                history = list(csv.DictReader(handle))
            total_seconds += sum(float(row['epoch_seconds']) for row in history)
            assert int(min(history, key=lambda r:float(r['val_loss']))['epoch']) == summary['best_epoch']
            target = OUTPUT/f'{name}_{fold}_seed1.json'
            digest = hashlib.sha256(Path(summary['checkpoint_path']).read_bytes()).hexdigest()
            if target.exists():
                record = json.loads(target.read_text())
                assert record['checkpoint_sha256'] == digest
            else:
                if name == '1s_overlap0':
                    source = ROOT/f'results/ehunam/lr_schedulers_posthoc_test/plateau8_{fold}_seed1.json'
                    record = json.loads(source.read_text())
                    record['reused_from'] = str(source)
                else:
                    result, matrix, classes = evaluate_test_summary(path, device, batch_size=8)
                    assert result['test_subject'] == fold and result['samples'] == summary['split_sizes']['test']
                    record = dict(result, confusion_matrix=matrix.tolist(), classes=classes)
                record.update(variant=name, checkpoint_sha256=digest,
                    validation_macro_f1=summary['best_val_f1_macro'],
                    test_windows=summary['split_sizes']['test'],
                    recording_groups_match_reference=True,
                    recording_group_count=len(current_groups),
                    reference_recording_group_count=len(reference_groups[fold]),
                    lr_scheduler=summary['lr_scheduler'],
                    lr_scheduler_patience=summary['lr_scheduler_patience'])
                target.write_text(json.dumps(record, indent=2)+'\n')
            records.append(record)
            print(name, fold, 'test Macro-F1', record['macro_f1'],
                  'accuracy', record['accuracy'], flush=True)
        report['variants'][name] = dict(duration_seconds=duration, overlap_percent=overlap,
            test_macro_f1_mean=float(np.mean([r['macro_f1'] for r in records])),
            test_accuracy_mean=float(np.mean([r['accuracy'] for r in records])),
            validation_macro_f1_mean=float(np.mean([r['validation_macro_f1'] for r in records])),
            training_validation_minutes=total_seconds/60,
            test_windows={r['test_subject']:r['test_windows'] for r in records})
        (OUTPUT/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    text = ('# EHUNAM: Fensterlänge und Überlappung, nachträgliche Testauswertung\n\n'
        'Seed1, gleiche Testpersonen A/D/F. Originale Checkpoints mit minimalem '
        'Validierungsverlust; kein neues Training oder Auswahl anhand der Testwerte. '
        'Alle Bedingungen verwenden Plateau-Steuerung mit Geduld 8. '
        'Die 1-s-Referenz stammt aus dem passenden Plateau8-Screening. '
        'Vorhandene Aufnahmegruppen bleiben in denselben Teilmengen wie in der '
        '1-s-Referenz. Überlappende Fenster überschreiten keine Aufnahmegruppen-Splitgrenze.\n\n'
        '| Fensterlänge in s | Überlappung in % | Test-Macro-F1 | Test-Accuracy | Trainings- und Validierungszeit über drei Folds in min |\n'
        '|---:|---:|---:|---:|---:|\n')
    for m in report['variants'].values():
        text += (f"| {m['duration_seconds']} | {m['overlap_percent']} | {m['test_macro_f1_mean']:.4f} "
                 f"| {m['test_accuracy_mean']:.4f} | {m['training_validation_minutes']:.1f} |\n")
    text += ('\nDie Kennzahlen werden zunächst pro Testperson bestimmt und anschließend '
        'gleich gewichtet gemittelt. Die Fensterbildung verändert auch die Testfenster '
        'und deren Anzahl. Das ist ein Vergleich verschiedener Fensterprotokolle, '
        'keine Auswertung auf identischen Eingabefenstern. Überlappende Testfenster '
        'sind korreliert. Laufzeiten stammen aus den ursprünglichen epoch_seconds '
        '(Training plus Validierung), nicht aus der nachträglichen Testauswertung.\n\n'
        'Reproduktion: `.venv/bin/python -u scripts/evaluate_ehunam_windowing_test.py`. '
        'Nur JSON und diese Dokumentation unter results/.\n')
    (OUTPUT/'README.md').write_text(text)
    print(text, flush=True)


if __name__ == '__main__':
    main()
