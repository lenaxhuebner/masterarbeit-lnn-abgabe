"""Posthoc test evaluation of learning-rate screening, without retraining."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from src.analysis.evaluate_ehunam_test_confusions import evaluate_test_summary

RUNS = ROOT / 'results/ehunam/runs'
BASE = RUNS / 'weekend_lstm_aggregation_search'
OUTPUT = ROOT / 'results/ehunam/lr_schedulers_posthoc_test'


def single(folder, seed):
    paths = sorted(folder.glob(f'lstm_seed{seed}_*_summary.json'))
    assert len(paths) == 1, (folder, paths)
    return paths[0]


def main():
    torch.set_num_threads(2)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    jobs = []
    for strategy in ('constant', 'plateau8', 'cosine'):
        for fold in 'adf':
            folder = (BASE/f'final_loso_seeds123/fold_test_{fold}' if strategy == 'constant'
                      else RUNS/f'lr_scheduler_screen/fold_{fold}_seed1'/
                           ('plateau_moderate' if strategy == 'plateau8' else 'cosine'))
            jobs.append((f'{strategy}_{fold}_seed1', strategy, fold, single(folder, 1)))
    for seed in (1, 2, 3):
        folder = BASE/'05_lr_scheduler/reduce_on_plateau'
        jobs.append((f'plateau4_f_seed{seed}', 'plateau4', 'f', single(folder, seed)))
    results = []
    for name, strategy, fold, path in jobs:
        summary = json.loads(path.read_text())
        target = OUTPUT/f'{name}.json'
        digest = hashlib.sha256(Path(summary['checkpoint_path']).read_bytes()).hexdigest()
        if target.exists():
            record = json.loads(target.read_text())
            assert record['checkpoint_sha256'] == digest
        else:
            if summary.get('test_f1_macro') is not None:
                result = dict(macro_f1=summary['test_f1_macro'], accuracy=summary['test_accuracy'],
                              loss=summary['test_loss'], source='original stored test evaluation')
            else:
                result, matrix, classes = evaluate_test_summary(path, device, batch_size=8)
                assert result['test_subject'] == fold
                result.update(confusion_matrix=matrix.tolist(), classes=classes,
                              source='new posthoc test evaluation')
            record = dict(result, name=name, strategy=strategy, test_subject=fold,
                seed=summary['seed'], summary_path=str(path), checkpoint_sha256=digest,
                validation_macro_f1=summary['best_val_f1_macro'],
                selection='minimum validation loss')
            target.write_text(json.dumps(record, indent=2)+'\n')
        results.append(record)
        print(name, 'test Macro-F1', record['macro_f1'], 'accuracy', record['accuracy'], flush=True)
    report = {'checkpoint_selection': 'minimum validation loss', 'screening': {}, 'plateau4_f': {}}
    for strategy in ('constant', 'plateau8', 'cosine', 'plateau4'):
        rows = [r for r in results if r['strategy'] == strategy]
        means = dict(test_macro_f1_mean=float(np.mean([r['macro_f1'] for r in rows])),
                     test_accuracy_mean=float(np.mean([r['accuracy'] for r in rows])),
                     test_loss_mean=float(np.mean([r['loss'] for r in rows])),
                     validation_macro_f1_mean=float(np.mean([r['validation_macro_f1'] for r in rows])),
                     runs=[r['name'] for r in rows])
        if strategy == 'plateau4':
            report['plateau4_f'] = means
        else:
            report['screening'][strategy] = means
    report['loso'] = {}
    for strategy, folder in [('constant', BASE/'final_loso_seeds123'),
                             ('plateau8', RUNS/'final_mlp_lstm_adaptive_lr_loso_seeds123_logged')]:
        folds = []
        for fold in 'abcdefg':
            runs = [json.loads(single(folder/f'fold_test_{fold}', seed).read_text()) for seed in (1,2,3)]
            folds.append({k:float(np.mean([r[k] for r in runs])) for k in
                          ('best_val_f1_macro', 'test_f1_macro', 'test_accuracy')})
        report['loso'][strategy] = {k:float(np.mean([f[k] for f in folds])) for k in folds[0]}
    (OUTPUT/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
