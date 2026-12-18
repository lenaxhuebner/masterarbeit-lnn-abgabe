"""Validation selection and paired reports for the two NFS-Fi time-scale queues."""

import json
from pathlib import Path

import numpy as np


def select_time_scale_trials(output_dir, search, modes, search_name, save):
    """Lock loss-selected trials after verifying a comparable validation-only search."""
    rows=[]
    for job in search:
        folder=output_dir/'search/seed_10'/search_name(job)
        result=json.loads((folder/'validation_results.json').read_text())
        assert result['test_evaluated'] is False
        assert not (folder/'results.json').exists() and not (folder/'test_predictions.npz').exists()
        cfg=json.loads((folder/'config.json').read_text())
        rows.append(dict(**job,folder=str(folder),validation=result,config=cfg))
    for row in rows[1:]:
        for key in ['full_initial_sha256','common_initial_sha256','splits_sha256','feature_control','parameter_count']:
            assert row['config'][key]==rows[0]['config'][key],key
    selected={mode:min((r for r in rows if r['mode']==mode),
        key=lambda r:(r['validation']['best_finetuning']['val_loss'],r['factor'])) for mode in modes}
    save(output_dir/'selection.json',dict(locked_before_test=True,criterion='Minimum target-validation loss, lower factor tie-break',
                                      candidates=rows,selected=selected))
    return selected


def summarize_time_scale_trials(output_dir, modes, save):
    """Summarize selected seed10 and fixed seed11/12 repeats without running a model."""
    if not (output_dir/'selection.json').exists():return 0
    selected=json.loads((output_dir/'selection.json').read_text())['selected'];rows=[]
    for seed in [10,11,12]:
        for mode in modes:
            path=Path(selected[mode]['folder']) if seed==10 else output_dir/f'final/seed_{seed}'/mode
            if not (path/'results.json').exists():continue
            rows.append(dict(seed=seed,mode=mode,factor=selected[mode]['factor'],
                result=json.loads((path/'results.json').read_text()),folder=str(path)))
    groups={}
    for mode in modes:
        values=[r['result'] for r in rows if r['mode']==mode]
        if values:groups[mode]=dict(n=len(values),**{m:dict(mean=float(np.mean([v[m] for v in values])),
            sample_std=float(np.std([v[m] for v in values],ddof=1)) if len(values)>1 else None)
            for m in ['test_accuracy','test_macro_f1']})
    paired=[]
    for seed in [10,11,12]:
        pair={r['mode']:r['result'] for r in rows if r['seed']==seed}
        if len(pair)==2:paired.append(dict(seed=seed,**{m:pair['real_scaled'][m]-pair['constant_one'][m]
            for m in ['test_accuracy','test_macro_f1']}))
    save(output_dir/'summary.json',dict(completed=len(rows),planned=6,results=rows,per_condition=groups,
        paired_real_minus_constant=paired,selection=str(output_dir/'selection.json'),
        note='Seed10 used for validation search; seeds11/12 fixed repeats. Three seeds, one target; exploratory known test.'))
    return len(rows)
