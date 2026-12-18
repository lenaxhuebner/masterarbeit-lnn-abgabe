"""Complete the Fold-F aggregation comparison with a linear head, sequentially."""
from copy import deepcopy
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUTPUT = ROOT / 'results/ehunam/linear_aggregation_fold_f'
BASE = ROOT / 'results/ehunam/runs/weekend_lstm_aggregation_search'
CONFIGS = ROOT / 'configs/ehunam/linear_aggregation_fold_f'


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def prepare():
    original = json.loads((BASE / 'settings/02_classifier_size__hidden_linear.json').read_text())
    assert original['lstm_classifier_hidden_size'] is None
    jobs = []
    for aggregation in ('attention', 'last_attention'):
        for seed in (1, 2, 3):
            name = f'{aggregation}_seed{seed}'
            settings = deepcopy(original)
            settings.update(lstm_aggregation=aggregation, seeds=[seed], evaluate_test=True,
                            results_dir=str((OUTPUT / 'runs' / name).relative_to(ROOT)))
            path = CONFIGS / f'{name}.json'
            save(path, settings)
            jobs.append(dict(name=name, aggregation=aggregation, seed=seed,
                             settings=str(path), result=str(OUTPUT/'jobs'/f'{name}.json')))
    plan = dict(test_subject='f', seeds=[1,2,3], jobs=jobs,
        source_settings=str(BASE/'settings/02_classifier_size__hidden_linear.json'),
        manifest_sha256=hashlib.sha256((ROOT/original['dataset_path']).read_bytes()).hexdigest(),
        checkpoint_selection='minimum validation loss',
        training='Full Fold-F training split; 100 epochs maximum, patience15; batch8; Adam lr0.001, weight decay0; LSTM39x2; linear classifier; unchanged encoder and length bucketing',
        baseline_note='Previous posthoc baseline evaluations were deleted at user request; no dependency on those files')
    save(OUTPUT/'plan.json', plan)
    return plan


def aggregate(plan):
    import numpy as np
    variants = {}
    for aggregation in ('attention', 'last_attention'):
        results = [json.loads(Path(j['result']).read_text()) for j in plan['jobs']
                   if j['aggregation'] == aggregation and Path(j['result']).exists()]
        if len(results) != 3:
            continue
        values = [r['runs'][0] for r in results]
        variants[aggregation] = dict(
            test_macro_f1_mean=float(np.mean([r['test_f1_macro'] for r in values])),
            test_macro_f1_std=float(np.std([r['test_f1_macro'] for r in values], ddof=1)),
            test_accuracy_mean=float(np.mean([r['test_accuracy'] for r in values])),
            validation_macro_f1_mean=float(np.mean([r['best_val_f1_macro'] for r in values])),
            seeds=[r['seed'] for r in values])
    save(OUTPUT/'comparison.json', dict(test_subject='f', head='linear',
         selection='validation only; test reported without changing configuration', variants=variants))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    plan = prepare()
    if args.prepare_only:
        print(OUTPUT/'plan.json')
        return
    import torch
    from src.experiments.config_runner import run_config
    from src.experiments.ehunam.run import run_multiple_seeds
    if not torch.cuda.is_available():
        raise RuntimeError('GPU unavailable; refusing unintended CPU training')
    torch.set_num_threads(4)
    save(OUTPUT/'status.json', dict(state='running', pid=os.getpid(), started=time.time()))
    try:
        for index, job in enumerate(plan['jobs'], start=1):
            if Path(job['result']).exists():
                print('REUSE', job['name'], flush=True)
                continue
            save(OUTPUT/'status.json', dict(state='running', pid=os.getpid(),
                 job=index, total_jobs=len(plan['jobs']), current=job['name'], updated=time.time()))
            print(f"START {index}/{len(plan['jobs'])}: {job['name']}", flush=True)
            result = run_config(settings_path=Path(job['settings']),
                                run_multiple_seeds=run_multiple_seeds, evaluate_test=True)
            assert result['runs'][0]['lstm_classifier_hidden_size'] is None
            save(Path(job['result']), result)
            aggregate(plan)
            print('FINISHED', job['name'], flush=True)
        aggregate(plan)
        save(OUTPUT/'status.json', dict(state='complete', completed_jobs=len(plan['jobs']),
                                      finished=time.time()))
    except Exception as error:
        save(OUTPUT/'status.json', dict(state='failed', error=repr(error), updated=time.time()))
        raise


if __name__ == '__main__':
    main()
