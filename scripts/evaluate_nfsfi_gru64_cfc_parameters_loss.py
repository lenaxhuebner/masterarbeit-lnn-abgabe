"""Re-evaluate new clean GRU64 models with exactly the existing block masks."""
import csv
import hashlib
import json
from pathlib import Path
import shutil

import evaluate_nfsfi_amplitude_difference_loss as evaluation

ROOT=evaluation.ROOT
OUT=ROOT/'results/nfs_fi/packet_loss_gru64_cfc_parameters_target1'
PREVIOUS=ROOT/'results/nfs_fi/packet_loss_amplitude_difference_target1'
evaluation.OUT=OUT
evaluation.CASES=['gru_no_time']
evaluation.PLANNED_METRICS=60
evaluation.MIN_FREE_GPU_MIB=2048
evaluation.GPU_MEMORY_FRACTION=.28
evaluation.REFERENCE_MASKS=PREVIOUS


def read(path):return json.loads(Path(path).read_text())


def reference(feature,seed,case):
    assert case=='gru_no_time'
    study=('gru64_normal_amplitude_cfc_parameters_target1' if feature=='amplitude'
           else 'gru64_difference_cfc_parameters_target1')
    return ROOT/f'results/nfs_fi/{study}/seed_{seed}/gru64'


evaluation.reference=reference


def combine():
    new=read(OUT/'summary.json');old=read(PREVIOUS/'summary.json')
    assert new['complete'] and old['complete']
    old_rows={(r['feature'],r['seed'],r['case'],r['rate'],r['mask_seed']):r for r in old['results']}
    for row in new['results']:
        key=(row['feature'],row['seed'],'gru_no_time',row['rate'],row['mask_seed'])
        assert row['mask_sha256']==old_rows[key]['mask_sha256']
        assert row['actual_loss']==old_rows[key]['actual_loss']
    groups=new['groups']+[g for g in old['groups'] if g['case']!='gru_no_time']
    evaluation.base.save(OUT/'combined_summary.json',dict(groups=groups,
        gru_source=str(OUT/'summary.json'),cfc_source=str(PREVIOUS/'summary.json'),
        note='New GRU64 PT LR .0001/WD .001; same existing clean CfC models reused. Exact mask arrays and hashes checked. No new training.'))
    rows=[]
    for feature in ['amplitude','amplitude_difference']:
        for rate in evaluation.RATES:
            row=dict(feature=feature,loss_rate=rate)
            for model in ['gru_no_time','cfc_real','cfc_constant']:
                g=next(g for g in groups if g['feature']==feature and g['case']==model and g['rate']==rate)
                for metric in ['accuracy','macro_f1']:row[model+'_'+metric]=100*g[metric]['mean']
            rows.append(row)
    with (OUT/'comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(dict(event='combined_results',rows=rows)),flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__).resolve(),ROOT/'scripts/evaluate_nfsfi_amplitude_difference_loss.py',
           ROOT/'scripts/evaluate_nfsfi_packet_loss.py',ROOT/'scripts/run_nfsfi_validation_comparison.py',
           ROOT/'scripts/queue_nfsfi_gru_cfc_training_parameters.py']
    assert not (OUT/'protocol.json').exists(),'Refusing existing evaluation'
    previous=read(PREVIOUS/'summary.json');assert previous['complete']
    for feature in ['amplitude','amplitude_difference']:
        for seed in [10,11,12]:
            cfg=read(reference(feature,seed,'gru_no_time')/'config.json')
            assert cfg['pt_lr']==.0001 and cfg['pt_weight_decay']==.001
            assert cfg['ft_mlp_lr']==.003 and cfg['ft_temporal_lr']==.0009 and cfg['ft_weight_decay']==.001
    evaluation.base.save(OUT/'provenance.json',dict(previous_evaluation=str(PREVIOUS),
        exact_existing_masks=True,new_training=False,
        sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}))
    snap=OUT/'source_snapshot';snap.mkdir(exist_ok=True)
    for p in files:shutil.copy2(p,snap/p.name)
    evaluation.main()
    combine()


if __name__=='__main__':
    try:main()
    except Exception as error:
        evaluation.status('failed',error=repr(error));raise
