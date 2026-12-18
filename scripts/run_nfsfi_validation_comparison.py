"""Fixed-split NFS-Fi GRU/CfC comparison with separate target validation."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from scipy.io import loadmat
from ncps.torch import CfCCell

ROOT=Path(__file__).resolve().parents[1]
REFERENCE=ROOT/'results/nfs_fi/official_demo'
OUT=ROOT/'results/nfs_fi/validation_gru_cfc_seed10'
GPU_MEMORY_FRACTION=.4
sys.path.insert(0,str(REFERENCE/'source'))
from GRU_model import GRUClassifier


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    # Replace the output path so a new report cannot overwrite linked historical copies.
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)


def split_plan():
    original=json.loads((REFERENCE/'split_manifest.json').read_text())
    source_train=next(v for v in original['datasets'].values() if len(v)==4710)
    source_val=json.loads((REFERENCE/'source_sample_ids.json').read_text())
    target_pool=next(v for v in original['datasets'].values() if len(v)==300)
    target_test=json.loads((REFERENCE/'FT_target_sample_ids.json').read_text())
    replay=next(v for v in original['datasets'].values() if len(v)==600)
    rng=np.random.default_rng(20261027);target_train=[];target_val=[]
    for label in range(10):
        candidates=[r for r in target_pool if r['label']==label];assert len(candidates)==30
        order=rng.permutation(30)
        target_train.extend(candidates[i] for i in order[:24])
        target_val.extend(candidates[i] for i in order[24:])
    splits=dict(source_train=source_train,source_val=source_val,replay=replay,
        target_train=target_train,target_val=target_val,target_test=target_test)
    ids={name:{r['id'] for r in rows} for name,rows in splits.items()}
    for name,rows in splits.items():assert len(ids[name])==len(rows)
    for a,b in [('source_train','source_val'),('target_train','target_val'),
                ('target_train','target_test'),('target_val','target_test')]:assert not ids[a]&ids[b]
    assert ids['replay']<=ids['source_train']
    assert ids['target_train']|ids['target_val']=={r['id'] for r in target_pool}
    path=OUT/'splits.json'
    if path.exists():assert json.loads(path.read_text())==splits
    else:save(path,splits)
    return splits


def load_bundle():
    """Keep official370-dimensional inputs, verify native timing against embedding."""
    manifest=json.loads((REFERENCE/'data_manifest.json').read_text())
    original_rows=json.loads((REFERENCE/'loaded_samples.json').read_text())
    rows_by_domain={d:[r for r in original_rows if r['domain']==d] for d in range(1,6)}
    total=len(original_rows)
    signals=np.empty((total,240,370),dtype=np.float32)
    dt=np.zeros((total,240),dtype=np.float32);lengths=np.empty(total,dtype=np.int64)
    labels=np.empty(total,dtype=np.int64);lookup={};cursor=0;audits=[]
    cache=ROOT/'data/processed/nfs_fi/ratio_features'
    for entry in manifest['files']:
        domain=entry['domain'];path=ROOT/entry['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256']
        data=loadmat(path);sequences=data['data'][0];ys=data['label'][0]
        with (cache/f'domain_{domain:02d}_samples.csv').open() as f:time_rows=list(csv.DictReader(f))
        time_path=cache/f'domain_{domain:02d}_times.npy'
        times=np.load(time_path,mmap_mode='r')
        assert len(sequences)==len(time_rows)==len(rows_by_domain[domain])
        worst=0.;long=0
        for i,(x,y,row,record) in enumerate(zip(sequences,ys,time_rows,rows_by_domain[domain])):
            assert record['id']==f'domain{domain}_row{i}'
            assert x.shape==(240,370) and np.isfinite(x).all()
            assert hashlib.sha256(x.tobytes()).hexdigest()==record['sha256']
            label=int(np.argmax(y));assert label==int(row['label'])==record['label']
            t=times[int(row['frame_start']):int(row['frame_stop'])].astype(np.float64)
            assert len(t)==int(row['frame_count']) and np.all(np.diff(t)>0)
            original_dt=np.diff(t,prepend=t[0]);embedding=np.empty((len(t),16))
            for k in range(8):
                scale=2**(2*(k+1)/16)
                embedding[:,2*k]=np.sin(original_dt*10/scale)
                embedding[:,2*k+1]=np.cos(original_dt*10/scale)
            indices=np.floor(np.linspace(0,len(t)-1,240)+.5).astype(int) if len(t)>240 else np.arange(len(t))
            length=len(indices);last=int(np.flatnonzero(~((x[:,0]==-1)&(x[:,1]==-1)))[-1])
            assert last+1==length
            error=float(np.max(np.abs(x[:length,:16]-embedding[indices])))
            assert error<1e-5,(domain,i,error)
            worst=max(worst,error);long+=int(len(t)>240)
            retained=t[indices];intervals=np.diff(retained,prepend=retained[0])
            signals[cursor]=x.astype(np.float32);dt[cursor,:length]=intervals.astype(np.float32)
            lengths[cursor]=length;labels[cursor]=label;lookup[record['id']]=cursor;cursor+=1
        audits.append(dict(domain=domain,samples=len(sequences),max_time_embedding_error=worst,long_sequences=long,
            source_sha256=entry['sha256'],time_cache_sha256=hashlib.sha256(time_path.read_bytes()).hexdigest(),
            time_manifest_sha256=hashlib.sha256((cache/f'domain_{domain:02d}_samples.csv').read_bytes()).hexdigest()))
        del data,sequences
        print('VERIFIED_DOMAIN',domain,'time_error',worst,flush=True)
    assert cursor==total
    save(OUT/'data_verification.json',dict(samples=total,domains=audits,
        note='Official inputs unchanged. Extra native deltas from existing float32 relative-time cache, verified against all official time-embedding rows.'))
    return signals,dt,lengths,labels,lookup


class Samples(Dataset):
    def __init__(self,records,bundle):
        self.records=records;self.x,self.dt,self.lengths,self.labels,lookup=bundle
        self.indices=[lookup[r['id']] for r in records]
    def __len__(self):return len(self.indices)
    def __getitem__(self,i):
        j=self.indices[i]
        return (torch.from_numpy(self.x[j]),torch.from_numpy(self.dt[j]),int(self.lengths[j]),int(self.labels[j]))


class Model(nn.Module):
    def __init__(self,kind,cfc_backbone_units=128,readout='last',input_size=370,gru_hidden_size=64,cfc_gate_mode='default',cfc_hidden_size=64):
        super().__init__();self.kind=kind;self.readout=readout;self.model=GRUClassifier(input_size,10,64,1)
        if readout not in ('last','mean','last_attention_max_attention_std'):raise ValueError(readout)
        if gru_hidden_size!=64:
            if kind!='gru' or readout not in ('last','mean'):raise ValueError('Wide GRU supports last/mean readout only')
            # Keep packet MLP64 and the 32-dimensional classifier head unchanged.
            self.model.gru=nn.GRU(64,gru_hidden_size,1,batch_first=True)
            self.model.fc[0]=nn.Linear(gru_hidden_size,32)
            self.model.hidden_size=gru_hidden_size
        if kind=='cfc':
            cell_type=CfCCell;extra={}
            if cfc_gate_mode!='default':
                from nfsfi_cfc_gate_ablation import AblatedCfCCell
                cell_type=AblatedCfCCell;extra=dict(gate_ablation=cfc_gate_mode)
            self.model.gru=cell_type(input_size=64,hidden_size=cfc_hidden_size,mode='default',
                backbone_activation='lecun_tanh',backbone_units=cfc_backbone_units,backbone_layers=1,backbone_dropout=0.,**extra)
            if cfc_hidden_size != 64:
                self.model.fc[0]=nn.Linear(cfc_hidden_size,32)
        if kind in ('cfc_autoncp','ltc'):
            if readout!='mean':raise ValueError('Liquid comparison uses masked mean readout')
            from nfsfi_liquid_models import build_cell
            self.model.gru,self.liquid_configuration=build_cell(kind)
        if readout=='last_attention_max_attention_std':
            # Independent common initialization for the wider head and attention,
            # irrespective of the architecture-specific recurrent initialization.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(20261027)
                self.attention=nn.Linear(64,1)
                self.model.fc[0]=nn.Linear(256,32)

    def summarize(self,states,lengths):
        valid=torch.arange(states.shape[1],device=states.device)[None,:]<lengths[:,None]
        last=states[torch.arange(len(lengths),device=states.device),lengths-1]
        logits=self.attention(states).squeeze(-1).masked_fill(~valid,-torch.inf)
        weights=logits.softmax(dim=1)
        attentive=(states*weights.unsqueeze(-1)).sum(dim=1)
        maximum=states.masked_fill(~valid.unsqueeze(-1),-torch.inf).amax(dim=1)
        variance=(weights.unsqueeze(-1)*(states-attentive.unsqueeze(1)).square()).sum(dim=1)
        std=torch.sqrt(variance+1e-8)
        return torch.cat((last,attentive,maximum,std),dim=1)

    def forward(self,x,dt,lengths):
        if self.kind=='gru' and self.readout=='last':return self.model(x,(lengths-1).cpu().numpy())[0]
        encoded=self.model.mlp(x);h=x.new_zeros(x.shape[0],self.model.gru.hidden_size if self.kind=='cfc' else 64)
        if self.kind in ('cfc_autoncp','ltc'):
            from nfsfi_liquid_models import pool_sequence
            pooled=pool_sequence(self.model.gru,self.kind,encoded,dt,lengths,self.training)
            return self.model.classifier(self.model.fc(pooled))
        if self.kind=='gru':
            states,_=self.model.gru(encoded)
            if self.readout=='last_attention_max_attention_std':pooled=self.summarize(states,lengths)
            else:
                valid=torch.arange(x.shape[1],device=x.device)[None,:]<lengths[:,None]
                pooled=(states*valid.unsqueeze(-1)).sum(1)/lengths[:,None]
            return self.model.classifier(self.model.fc(pooled))
        pooled=torch.zeros_like(h)
        states=[]
        for step in range(int(lengths.max().item())):
            _,candidate=self.model.gru(encoded[:,step],h,dt[:,step:step+1])
            valid=(step<lengths).unsqueeze(1)
            h=torch.where(valid,candidate,h)
            if self.readout=='mean':pooled=pooled+torch.where(valid,h,torch.zeros_like(h))
            if self.readout=='last_attention_max_attention_std':states.append(h)
        if self.readout=='mean':h=pooled/lengths[:,None]
        if self.readout=='last_attention_max_attention_std':h=self.summarize(torch.stack(states,dim=1),lengths)
        return self.model.classifier(self.model.fc(h))


def time_control(bundle,splits,mode):
    """Control both time channels using a constant estimated from source train only."""
    scaled_modes=('no_embedding_train_mean','no_embedding_constant_one')
    if mode not in ('native','constant_cell','constant_all','no_embedding','no_embedding_constant')+scaled_modes:raise ValueError(mode)
    x,dt,lengths,labels,lookup=bundle
    indices=[lookup[r['id']] for r in splits['source_train']]
    intervals=np.concatenate([dt[i,1:lengths[i]] for i in indices])
    assert np.all(intervals>0)
    constant=float(np.mean(intervals,dtype=np.float64))
    if mode in ('no_embedding','no_embedding_constant')+scaled_modes:
        valid=np.arange(dt.shape[1])[None,:]<lengths[:,None]
        x[:,:,:16]=np.where(valid[:,:,None],0.,-1.)
    if mode in ('constant_cell','constant_all','no_embedding_constant'):
        positions=np.arange(dt.shape[1])[None,:]
        valid=positions<lengths[:,None]
        dt[:]=np.where(valid & (positions>0),constant,0)
        if mode=='constant_all':
            for k in range(8):
                argument=dt*10/2**(2*(k+1)/16)
                x[:,:,2*k]=np.where(valid,np.sin(argument),-1)
                x[:,:,2*k+1]=np.where(valid,np.cos(argument),-1)
    if mode=='no_embedding_train_mean':dt[:]=dt/constant
    if mode=='no_embedding_constant_one':
        positions=np.arange(dt.shape[1])[None,:]
        dt[:]=((positions>0)&(positions<lengths[:,None])).astype(dt.dtype)
    result=dict(mode=mode,constant_seconds=constant,
        estimated_from='Positive intervals of source_train only',
        first_delta=0,padding_delta=0,
        embedding=('All16 channels zero at valid packets; padding -1' if mode in ('no_embedding','no_embedding_constant')+scaled_modes
                   else 'Constant-interval sin/cos' if mode=='constant_all' else 'Original native sin/cos'))
    if mode in scaled_modes:
        result.update(time_unit='Dimensionless source-training mean intervals',
            transformation='native_delta/source_train_mean' if mode==scaled_modes[0] else 'constant_one_at_positive_valid_steps',
            source_mean_seconds=constant)
    return result


def feature_control(bundle,mode='full',epsilon=1e-8):
    """Label-free amplitude extraction/normalization over each valid window only."""
    if mode not in ('full','amplitude','amplitude_sequence_zscore','amplitude_difference','amplitude_difference_dt','amplitude_difference_sign'):raise ValueError(mode)
    if mode=='full':return bundle,dict(mode=mode,input_size=370)
    x,dt,lengths,labels,lookup=bundle
    if mode in ('amplitude_difference','amplitude_difference_dt','amplitude_difference_sign'):
        # Keep a matched extra input channel in all three temporal comparisons.
        # It is zero except in the GRU variant explicitly receiving delta time.
        signals=np.full((len(x),x.shape[1],118),-1,dtype=np.float32)
        for i,n in enumerate(lengths):
            a=x[i,:n,19:136].astype(np.float64)
            difference=np.diff(a,axis=0,prepend=a[:1])
            signals[i,:n,:117]=np.sign(difference) if mode=='amplitude_difference_sign' else difference
            signals[i,:n,117]=dt[i,:n] if mode=='amplitude_difference_dt' else 0
        assert np.isfinite(signals).all()
        return (signals,dt,lengths,labels,lookup),dict(mode=mode,input_size=118,
            source_columns=[19,136],amplitude_features=117,
            transformation=('Exact sign of adjacent amplitude difference, threshold0; first packet zero' if mode=='amplitude_difference_sign'
                            else 'Adjacent amplitude differences; first valid packet zero; no division by time'),
            extra_channel='True delta seconds' if mode=='amplitude_difference_dt' else 'Zero dummy channel',
            statistics='No fitted statistics, no per-sequence zscore, no label access',
            exclusions='No RSSI, phase, or16-time-embedding; padding -1 remains excluded',
            timing='Original timestamps and packet count unchanged; native deltas separate for CfC',
            causality='Only current and previous packet amplitude needed')
    signals=np.full((len(x),x.shape[1],117),-1,dtype=np.float32)
    constant_channels=0;max_mean_error=0.;max_std_error=0.
    for i,n in enumerate(lengths):
        a=x[i,:n,19:136].astype(np.float64)
        if mode=='amplitude_sequence_zscore':
            mean=a.mean(axis=0,keepdims=True);sd=a.std(axis=0,keepdims=True)
            variable=sd>epsilon;constant_channels+=int((~variable).sum())
            a=np.divide(a-mean,sd,out=np.zeros_like(a),where=variable)
        signals[i,:n]=a
        if mode=='amplitude_sequence_zscore':
            z=signals[i,:n].astype(np.float64)
            max_mean_error=max(max_mean_error,float(np.abs(z.mean(0)).max()))
            if variable.any():max_std_error=max(max_std_error,float(np.abs(z.std(0)[variable[0]]-1).max()))
    assert np.isfinite(signals).all()
    if mode=='amplitude_sequence_zscore':assert max_mean_error<1e-5 and max_std_error<1e-5
    return (signals,dt,lengths,labels,lookup),dict(mode=mode,input_size=117,
        source_columns=[19,136],epsilon=epsilon,constant_channels_zeroed=constant_channels,
        max_abs_normalized_mean=max_mean_error,max_abs_normalized_std_minus_one=max_std_error,
        statistics='Own valid sequence packets per subcarrier, population std; no labels or other samples',
        exclusions='No RSSI, phase, time embedding. Padding -1 excluded from normalization.',
        causality='Offline full-window classification; statistics unavailable before window completion')


def run(kind,readout='last',pt_lr=.001,pt_weight_decay=.01,run_name=None,baseline_config=None,
        seed=10,splits_override=None,time_mode='native',packet_loss_augmentation=False,feature_mode='full',
        ft_mlp_lr=.003,ft_temporal_lr=.0009,evaluate_test=True,gru_hidden_size=64,
        cfc_backbone_units=128,cfc_gate_mode='default',cfc_hidden_size=64):
    from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
    run_dir=OUT/(run_name or kind);run_dir.mkdir(parents=True,exist_ok=True)
    status_path=run_dir/'status.json'
    def status(stage,**kwargs):save(status_path,dict(stage=stage,pid=os.getpid(),**kwargs))
    if (run_dir/'metrics.jsonl').exists():raise RuntimeError(f'Refusing overwrite: {run_dir}')
    status('loading_data');torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('GPU unavailable')
    torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION,device=0)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    if splits_override is None:splits=split_plan()
    else:
        splits=json.loads(Path(splits_override).read_text())
        if (OUT/'splits.json').exists():assert json.loads((OUT/'splits.json').read_text())==splits
        else:save(OUT/'splits.json',splits)
    bundle=load_bundle()
    timing=time_control(bundle,splits,time_mode)
    bundle,feature_info=feature_control(bundle,feature_mode)
    save(run_dir/'feature_control.json',feature_info)
    loaders={}
    for offset,name in enumerate(['source_train','source_val','replay','target_train','target_val','target_test']):
        if name=='target_test' and not evaluate_test:continue
        size=128 if name=='replay' else 64
        dataset=Samples(splits[name],bundle)
        if packet_loss_augmentation and name in ('source_train','replay','target_train'):
            from nfsfi_packet_loss_augmentation import AugmentedSamples
            dataset=AugmentedSamples(dataset,seed=seed,stream=name)
        loaders[name]=DataLoader(dataset,batch_size=size,
            shuffle=name in ['source_train','replay','target_train'],num_workers=0,
            generator=torch.Generator().manual_seed(seed+offset))
    np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    model=Model(kind,readout=readout,input_size=feature_info['input_size'],gru_hidden_size=gru_hidden_size,
                cfc_backbone_units=cfc_backbone_units,cfc_gate_mode=cfc_gate_mode,cfc_hidden_size=cfc_hidden_size).cuda();criterion=nn.CrossEntropyLoss()
    def common_hash():
        h=hashlib.sha256()
        for name,value in model.state_dict().items():
            if '.gru.' not in name:h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    initial_hash=common_hash()
    full_initial=hashlib.sha256()
    for name,value in model.state_dict().items():
        full_initial.update(name.encode());full_initial.update(value.detach().cpu().numpy().tobytes())
    config=dict(model=kind,seed=seed,split_seed=20261027,
        **{name:len(records) for name,records in splits.items()},batch_size=64,
        pt_epochs=50,ft_epochs=200,pt_lr=pt_lr,ft_mlp_lr=ft_mlp_lr,ft_temporal_lr=ft_temporal_lr,
        pt_weight_decay=pt_weight_decay,ft_weight_decay=.001,readout=readout,
        readout_features=256 if readout=='last_attention_max_attention_std' else (cfc_hidden_size if kind=='cfc' else gru_hidden_size),
        finetuning_attention='Trainable at recurrent lr .0009 if present',
        timing_control=timing,
        feature_control=feature_info,
        packet_loss_augmentation=dict(enabled=packet_loss_augmentation,rates=[0,.2,.5,.7],
            patterns=['iid','block'],scope='source_train,target_train,replay only',
            masks='Deterministic per phase/epoch/sample, paired across architectures',
            validation='Uncorrupted',time='Real intervals accumulated after deletion',retain_endpoints=True),
        pretraining_selection='Minimum source validation loss over fixed50 epochs',
        finetuning_selection='Minimum target validation loss over fixed200 epochs',
        test='Only after selection; previously inspected target split, exploratory comparison',
        time_input=f'Embedding: {timing["embedding"]}; CfC additionally gets deltas controlled by {time_mode}; GRU ignores separate deltas',
        architecture=f'Packet MLP {feature_info["input_size"]}->128->64, original projection/classifier, hidden64, readout={readout}, padding excluded; CfC backbone128x1 lecun_tanh',
        parameter_count=sum(p.numel() for p in model.parameters()),common_initial_sha256=initial_hash,
        full_initial_sha256=full_initial.hexdigest(),
        splits_sha256=hashlib.sha256((OUT/'splits.json').read_bytes()).hexdigest(),
        torch=torch.__version__,gpu=torch.cuda.get_device_name(0),gpu_memory_fraction=GPU_MEMORY_FRACTION)
    if kind in ('cfc','cfc_autoncp','ltc'):
        baseline=json.loads(Path(baseline_config or OUT/'gru/config.json').read_text())
        assert baseline['common_initial_sha256']==initial_hash
        assert baseline['splits_sha256']==config['splits_sha256']
    save(run_dir/'config.json',config)
    if kind in ('cfc_autoncp','ltc'):
        from nfsfi_liquid_models import parameter_audit
        config.update(recurrent_configuration=model.liquid_configuration,
            parameter_audit=parameter_audit(model,kind),
            architecture=f'Packet MLP {feature_info["input_size"]}->128->64, {kind}, motor/state64 masked mean, projection64->32->32->10',
            time_input='Native positive gaps in seconds; first0; LTC internally clamps to1e-6 seconds')
        save(run_dir/'config.json',config)
    if cfc_gate_mode!='default' or cfc_backbone_units!=128 or cfc_hidden_size!=64:
        config.update(cfc_gate_mode=cfc_gate_mode,cfc_backbone_units=cfc_backbone_units,
            cfc_hidden_size=cfc_hidden_size,
            architecture=f'Packet MLP {feature_info["input_size"]}->128->64, CfC hidden{cfc_hidden_size} backbone{0 if cfc_gate_mode=="single_no_backbone" else cfc_backbone_units}, gate={cfc_gate_mode}; unused heads removed, mean readout, projection{cfc_hidden_size}->32->32->10')
        save(run_dir/'config.json',config)
    if gru_hidden_size!=64:
        config.update(gru_hidden_size=gru_hidden_size,
            architecture=f'Packet MLP {feature_info["input_size"]}->128->64, GRU input64 hidden{gru_hidden_size}, mean/last readout, projection {gru_hidden_size}->32->32, classifier32->10; padding excluded')
        save(run_dir/'config.json',config)
    if not evaluate_test:
        config['test']='Withheld during hyperparameter search; no test DataLoader; selected configurations evaluated only after validation selection'
        save(run_dir/'config.json',config)
    eye=torch.eye(10,device='cuda')
    def move(batch):return [a.cuda(non_blocking=True) for a in batch]
    def evaluate(loader,collect=False):
        model.eval();loss_sum=correct=total=0;truth=[];pred=[];prob=[]
        with torch.no_grad():
            for batch in loader:
                x,dt,lengths,y=move(batch);logits=model(x,dt,lengths);loss=criterion(logits,eye[y])
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite evaluation loss')
                n=len(y);loss_sum+=loss.item()*n;correct+=(logits.argmax(1)==y).sum().item();total+=n
                if collect:
                    truth.append(y.cpu().numpy());pred.append(logits.argmax(1).cpu().numpy());prob.append(logits.softmax(1).cpu().numpy())
        result=dict(loss=loss_sum/total,accuracy=correct/total,samples=total)
        return (result,[np.concatenate(a) for a in [truth,pred,prob]]) if collect else result
    def checkpoint(name,epoch,val):
        torch.save(dict(state=model.state_dict(),epoch=epoch,val_loss=val['loss'],config=config),run_dir/name)
    started=time.monotonic();best_pt=best_ft=float('inf');history=[]
    optimizer=torch.optim.AdamW(model.parameters(),lr=pt_lr,weight_decay=pt_weight_decay)
    replay_iter=None
    for phase,epochs,train_name,val_name in [('pretraining',50,'source_train','source_val'),('finetuning',200,'target_train','target_val')]:
        if phase=='finetuning':
            weights=torch.load(run_dir/'best_pretraining.pt',map_location='cuda');model.load_state_dict(weights['state'])
            for p in model.model.fc.parameters():p.requires_grad=False
            for p in model.model.classifier.parameters():p.requires_grad=False
            temporal=list(model.model.gru.parameters())
            if hasattr(model,'attention'):temporal+=list(model.attention.parameters())
            optimizer=torch.optim.AdamW([dict(params=model.model.mlp.parameters(),lr=ft_mlp_lr),
                dict(params=temporal,lr=ft_temporal_lr)],weight_decay=.001)
            replay_iter=iter(loaders['replay'])
        for epoch in range(1,epochs+1):
            if packet_loss_augmentation:
                for name in ([train_name,'replay'] if phase=='finetuning' else [train_name]):
                    loaders[name].dataset.set_epoch(epoch,phase)
            begin=time.monotonic();model.train();train_loss=correct=total=0
            for batch in loaders[train_name]:
                x,dt,lengths,y=move(batch);optimizer.zero_grad(set_to_none=True)
                logits=model(x,dt,lengths);loss=criterion(logits,eye[y])
                if phase=='finetuning':
                    try:replay=next(replay_iter)
                    except StopIteration:replay_iter=iter(loaders['replay']);replay=next(replay_iter)
                    sx,sd,sl,sy=move(replay);loss=loss+criterion(model(sx,sd,sl),eye[sy])
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
                loss.backward();optimizer.step()
                n=len(y);train_loss+=loss.item()*n;correct+=(logits.detach().argmax(1)==y).sum().item();total+=n
            validation=evaluate(loaders[val_name])
            row=dict(phase=phase,epoch=epoch,loss=train_loss/total,accuracy=correct/total,
                val_loss=validation['loss'],val_accuracy=validation['accuracy'],seconds=time.monotonic()-begin)
            if packet_loss_augmentation:
                row['augmentation']={name:loaders[name].dataset.audit() for name in
                    ([train_name,'replay'] if phase=='finetuning' else [train_name])}
                if kind=='cfc':
                    reference_history=json.loads(Path(baseline_config or OUT/'gru/config.json').with_name('history.json').read_text())
                    expected=next(r for r in reference_history if r['phase']==phase and r['epoch']==epoch)
                    assert row['augmentation']==expected['augmentation'],'Architecture-dependent augmentation masks'
            if phase=='pretraining' and validation['loss']<best_pt:
                best_pt=validation['loss'];checkpoint('best_pretraining.pt',epoch,validation)
            if phase=='finetuning' and validation['loss']<best_ft:
                best_ft=validation['loss'];checkpoint('best_finetuning.pt',epoch,validation)
            history.append(row)
            with (run_dir/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            status('training',phase=phase,completed_epochs=epoch,total_epochs=epochs,metrics=row)
            print(json.dumps(row),flush=True)
    save(run_dir/'history.json',history)
    if not evaluate_test:
        result=dict(best_pretraining=min((r for r in history if r['phase']=='pretraining'),key=lambda r:r['val_loss']),
            best_finetuning=min((r for r in history if r['phase']=='finetuning'),key=lambda r:r['val_loss']),
            completed_pt_epochs=50,completed_ft_epochs=200,test_evaluated=False,seconds=time.monotonic()-started)
        save(run_dir/'validation_results.json',result);status('completed_validation_only',**result)
        return
    selected=torch.load(run_dir/'best_finetuning.pt',map_location='cuda');model.load_state_dict(selected['state'])
    status('evaluating',best_ft_epoch=selected['epoch'])
    test,arrays=evaluate(loaders['target_test'],collect=True);truth,pred,prob=arrays
    np.testing.assert_array_equal(truth,[r['label'] for r in splits['target_test']])
    np.savez_compressed(run_dir/'test_predictions.npz',y_true=truth,y_pred=pred,probabilities=prob,
        sample_ids=np.array([r['id'] for r in splits['target_test']]))
    result=dict(test_accuracy=float(accuracy_score(truth,pred)),test_macro_f1=float(f1_score(truth,pred,average='macro')),
        test_loss=test['loss'],test_samples=len(truth),best_pt_epoch=torch.load(run_dir/'best_pretraining.pt',map_location='cpu')['epoch'],
        best_ft_epoch=selected['epoch'],completed_pt_epochs=50,completed_ft_epochs=200,
        confusion_counts=confusion_matrix(truth,pred,labels=np.arange(10)).tolist(),seconds=time.monotonic()-started)
    save(run_dir/'results.json',result);save(run_dir/'history.json',history);status('completed',**result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--model',choices=['gru','cfc']);parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    try:
        OUT.mkdir(parents=True,exist_ok=True)
        if args.prepare_only:split_plan();load_bundle()
        elif args.model:run(args.model)
        else:parser.error('Specify --model or --prepare-only')
    except Exception as error:
        import traceback
        target=OUT/args.model if args.model else OUT
        save(target/'status.json',dict(stage='failed',error=repr(error)));traceback.print_exc();sys.exit(1)
