"""Add a matched constant-time CfC to the completed amplitude-difference pilot."""
import fcntl
import json
import os
from pathlib import Path
import sys
import time

import run_nfsfi_validation_comparison as base

ROOT=base.ROOT
OUT=ROOT/'results/nfs_fi/amplitude_differences_target1_seed10'
SPLIT=ROOT/'results/nfs_fi/overnight_mean_time/target_01/splits.json'


def status(stage,**kwargs):
    base.save(OUT/'queue_status.json',dict(stage=stage,pid=os.getpid(),**kwargs))


def main():
    lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    reference=json.loads((OUT/'cfc_real/config.json').read_text())
    assert reference['feature_control']['mode']=='amplitude_difference'
    assert reference['timing_control']['mode']=='no_embedding'
    if (OUT/'cfc_constant/metrics.jsonl').exists():raise RuntimeError('Refusing existing constant-time run')
    initial=json.loads((OUT/'comparison.json').read_text())
    if not (OUT/'comparison_initial_three.json').exists():base.save(OUT/'comparison_initial_three.json',initial)
    base.save(OUT/'constant_control_protocol.json',dict(target=1,seed=10,model='cfc',
        reference='cfc_real',run_name='cfc_constant',feature_mode='amplitude_difference',
        time_mode='no_embedding_constant',input='117 amplitude differences plus zero channel, identical to cfc_real',
        constant_source='Mean positive native interval of source_train only',
        expected_constant_seconds=reference['timing_control']['constant_seconds'],
        first_delta=0,padding_delta=0,pt_epochs=50,ft_epochs=200,
        unchanged='Initialization,architecture,features,splits,batch order,learning rates,weight decay,validation selection,epochs',
        interpretation='Matched time control trained from scratch, not changing inference time alone',
        limitations='One target/seed, previously inspected test, official domain amplitude scaling retained'))
    status('running',case='cfc_constant',child_pid=os.getpid(),log=str(OUT/'cfc_constant.log'))
    base.OUT=OUT;started=time.monotonic()
    base.run('cfc',readout='mean',pt_lr=.0001,pt_weight_decay=.001,run_name='cfc_constant',
        baseline_config=OUT/'cfc_real/config.json',seed=10,splits_override=SPLIT,
        time_mode='no_embedding_constant',feature_mode='amplitude_difference')
    config=json.loads((OUT/'cfc_constant/config.json').read_text())
    for key in ['model','seed','source_train','source_val','target_train','target_val','target_test','replay',
                'batch_size','pt_epochs','ft_epochs','pt_lr','ft_mlp_lr','ft_temporal_lr',
                'pt_weight_decay','ft_weight_decay','readout','parameter_count',
                'common_initial_sha256','splits_sha256','feature_control']:
        assert config[key]==reference[key],key
    assert config['timing_control']['constant_seconds']==reference['timing_control']['constant_seconds']
    history=json.loads((OUT/'cfc_constant/history.json').read_text())
    result=json.loads((OUT/'cfc_constant/results.json').read_text())
    combined=initial
    combined['results']['cfc_constant']=dict(test=result,
        pretraining=min((r for r in history if r['phase']=='pretraining'),key=lambda r:r['val_loss']))
    combined['completed']=len(combined['results']);combined['planned']=4
    combined['cfc_real_minus_constant']={k:combined['results']['cfc_real']['test'][k]-result[k]
        for k in ['test_accuracy','test_macro_f1']}
    combined['matched_constant_control']='Same inputs/init/splits/training, constant direct time; GRU with time remains auxiliary control'
    base.save(OUT/'comparison.json',combined)
    status('completed',case='cfc_constant',completed=4,planned=4,elapsed_seconds=time.monotonic()-started)


if __name__=='__main__':
    try:main()
    except Exception as error:
        import traceback
        status('failed',case='cfc_constant',error=repr(error));traceback.print_exc();sys.exit(1)
