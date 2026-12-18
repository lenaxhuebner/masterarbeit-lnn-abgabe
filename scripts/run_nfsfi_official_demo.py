"""Run pinned author GRU demo with hardware/path changes and read-only observers."""
import difflib
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/nfs_fi/official_demo'
SOURCE=OUT/'source'
RUN=OUT/'run_seed10'
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'data/processed/nfs_fi/matplotlib_cache'))


def save(name,value):
    path=OUT/name;tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)


def status(stage,**kwargs):save('training_status.json',dict(stage=stage,pid=os.getpid(),**kwargs))


def main():
    import numpy as np
    import torch
    import scipy
    import scipy.io
    import h5py
    from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
    RUN.mkdir(exist_ok=True)
    if (OUT/'metrics.json').exists():raise RuntimeError('Completed demo already exists; refusing overwrite')
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    gpu_fraction=float(os.environ.get('NFSFI_GPU_MEMORY_FRACTION','1'))
    if not 0<gpu_fraction<=1:raise ValueError('Invalid GPU memory fraction')
    if gpu_fraction<1:torch.cuda.set_per_process_memory_fraction(gpu_fraction,device=0)
    sys.path.insert(0,str(SOURCE))
    import tool_repo
    versions=json.loads((ROOT/'results/nfs_fi/audit/source_versions.json').read_text())
    for name in ['main_demo.py','tool_repo.py','GRU_model.py','domain_adaption_tools.py']:
        assert hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()==versions['files'][name]['sha256']
    data_manifest=json.loads((OUT/'data_manifest.json').read_text())
    assert [r['domain'] for r in data_manifest['files']]==[1,2,3,4,5]
    for entry in data_manifest['files']:
        path=ROOT/entry['file'];assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256']
    # Dataset observers only record data and IDs; no RNG use or modification.
    sample_ids={};dataset_records={}
    original_load=tool_repo.load_data_selected
    def load_data(*args,**kwargs):
        result=original_load(*args,**kwargs)
        sequences,labels,domains=result
        counts={};rows=[]
        for x,y,d in zip(sequences,labels,domains):
            domain=int(np.asarray(d).squeeze());i=counts.get(domain,0);counts[domain]=i+1
            assert x.shape==(240,370) and np.isfinite(x).all()
            record=dict(id=f'domain{domain}_row{i}',domain=domain,row=i,
                label=int(np.argmax(y)),sha256=hashlib.sha256(x.tobytes()).hexdigest())
            sample_ids[id(x)]=record;rows.append(record)
        save('loaded_samples.json',rows)
        return result
    tool_repo.load_data_selected=load_data
    original_dataset=tool_repo.SequenceDataset.__init__
    def dataset_init(self,sequences,labels):
        original_dataset(self,sequences,labels)
        records=[]
        for x,y,index in zip(self.sequences,self.labels,self.seq_len_list):
            record=sample_ids.get(id(x))
            if record is None:
                # Never invent an ID if loader copies changed object identity.
                record=dict(sha256=hashlib.sha256(x.tobytes()).hexdigest(),label=int(np.argmax(y)))
            records.append(dict(**record,last_valid_index=int(np.asarray(index).squeeze())))
        assert np.all(self.seq_len_list>=0) and np.all(self.seq_len_list<240)
        dataset_records[id(self)]=records
    tool_repo.SequenceDataset.__init__=dataset_init
    events=[];original_test=tool_repo.test_model
    def test_model(model,data_loader,device,logger,path,name,epoch,limit):
        result=original_test(model,data_loader,device,logger,path,name,epoch,limit)
        records=dataset_records[id(data_loader.dataset)]
        save(f'{name}_sample_ids.json',records)
        row=dict(name=name,epoch=epoch+1,epoch_limit=limit,accuracy_percent=float(result),samples=len(records))
        events.append(row)
        with (OUT/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        status('training',phase='fine_tuning' if name.startswith('FT_') else 'pretraining',metrics=row)
        return result
    tool_repo.test_model=test_model
    original=(SOURCE/'main_demo.py').read_text()
    adapted=original
    replacements={
        'DEVICE_ID = 1':'DEVICE_ID = 0',
        "FILE_PATH = '/Data/lixin/P2C_project/NFS_Fi'":f'FILE_PATH = {str(ROOT/"data/raw/nfs_fi/official_processed_demo")!r}',
        "Save_root_dir = parent_directory + '/Result_demo/demo/'":f'Save_root_dir = {str(RUN)+os.sep!r}',
    }
    for before,after in replacements.items():
        assert adapted.count(before)==1,before
        adapted=adapted.replace(before,after)
    (OUT/'main_demo_adapted.py').write_text(adapted)
    (OUT/'hardware_paths.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),adapted.splitlines(True),fromfile='original/main_demo.py',tofile='adapted/main_demo.py')))
    save('config.json',dict(repository=versions['repository'],commit=versions['commit'],seed=10,
        target_domain=1,source_domains=[2,3,4,5],pt_epochs=50,ft_epochs_max=200,batch_size=64,
        target_examples_per_class=30,missing_ft_classes=False,source_replay=True,
        early_stop='Target test accuracy >90 percent, retained exactly from demo',
        caveat='Own author-demo run, not WiAnchor reproduction or independent test evaluation',
        python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,h5py=h5py.__version__,
        cuda_runtime=torch.version.cuda,gpu=torch.cuda.get_device_name(0),threads=4,
        gpu_memory_fraction=gpu_fraction,concurrent_training=gpu_fraction<1,
        source_sha256=versions['files'],dataset_revision=data_manifest['dataset_revision']))
    status('loading_data');started=time.monotonic()
    scope={'__name__':'__main__','__file__':str(SOURCE/'main_demo.py')}
    exec(compile(adapted,str(OUT/'main_demo_adapted.py'),'exec'),scope)
    directory=RUN/'Result_PTFT_totalD5_D1'
    results={}
    for name in ['target','source','FT_target','FT_source']:
        truth=scipy.io.loadmat(directory/f'{name}_real_result.mat')['real_result'].ravel()
        prediction=scipy.io.loadmat(directory/f'{name}_pre_result.mat')['pre_result'].ravel()
        metric=dict(samples=len(truth),accuracy=float(accuracy_score(truth,prediction)),
            macro_f1=float(f1_score(truth,prediction,labels=np.arange(10),average='macro',zero_division=0)),
            confusion_counts=confusion_matrix(truth,prediction,labels=np.arange(10)).tolist())
        results[name]=metric
        assert abs(metric['accuracy']*100-[r for r in events if r['name']==name][-1]['accuracy_percent'])<1e-8
    results['seconds']=time.monotonic()-started
    results['note']='Final outputs of original demo; stopping used target test accuracy. No independent validation. No WiAnchor main-result reproduction.'
    save('metrics.json',results);save('history.json',events)
    save('split_manifest.json',dict(datasets={k:v for k,v in dataset_records.items()},
        source_train_rows=scope['train_size'],source_test_rows=scope['test_size_source'],
        target_ft_rows=len(scope['FT_dataset']),target_test_rows=len(scope['pure_test_dataset'])))
    status('completed',metrics=results)
    print('FINAL_RESULTS',json.dumps(results),flush=True)


if __name__=='__main__':
    try:main()
    except Exception as error:
        import traceback
        OUT.mkdir(parents=True,exist_ok=True);status('failed',error=repr(error));traceback.print_exc();sys.exit(1)
