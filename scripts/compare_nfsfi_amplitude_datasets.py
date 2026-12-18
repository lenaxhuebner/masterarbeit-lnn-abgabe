"""Train/validation amplitude diagnostics across NFS-Fi, EHUNAM, WISDOM, GJWiFi; PDF only."""
import csv
import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR','/tmp/nfsfi-cross-dataset-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score,f1_score

import run_nfsfi_validation_comparison as base
from compare_wisdom_gjwifi_time_amplitude import records as old_records
from plot_nfsfi_results import cm

ROOT=base.ROOT
OUT=ROOT/'results/nfs_fi/amplitude_dataset_comparison'
FIG=ROOT/'figures/nfs_fi/amplitude_dataset_comparison'
DATASETS=['NFS-Fi','EHUNAM','WISDOM','GJWiFi E1']
COLORS=['#2378a5','#38835c','#c9652a','#9560a5']
EH_PATH=ROOT/'data/manifests/ehunam/loso/fold_test_f.csv'
SOURCE_FILES={}
NFS_BUNDLE=None


def save(name,value):base.save(OUT/name,value)


def track(path):
    path=Path(path)
    SOURCE_FILES[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()


def records(name):
    if name in ['WISDOM','GJWiFi E1']:
        yield from old_records(name)
    elif name=='NFS-Fi':
        x,dt,lengths,labels,lookup=NFS_BUNDLE
        path=ROOT/'results/nfs_fi/overnight_mean_time/target_01/splits.json'
        splits=json.loads(path.read_text())
        for group in ['source_train','source_val','target_train','target_val']:
            for r in splits[group]:
                i=lookup[r['id']];n=int(lengths[i])
                yield dict(split=group,y=int(labels[i]),group=int(r['id'].split('_')[0][6:]),
                    recording=r['id'],id=r['id'],x=x[i,:n,19:136].astype(np.float64),
                    t=np.cumsum(dt[i,:n],dtype=np.float64),native_time=True)
    else:
        rows=list(csv.DictReader(EH_PATH.open()))
        paths={r['relative_path']:r for r in csv.DictReader((ROOT/'data/processed/ehunam/recordings_manifest.csv').open())}
        groups={s:{r['recording_group_id'] for r in rows if r['split']==s} for s in ['train','validation']}
        assert not groups['train']&groups['validation']
        cache=OrderedDict()
        for r in rows:
            if r['split'] not in ['train','validation']:continue
            key=r['relative_path']
            if key not in cache:
                info=paths[key]
                cache[key]=(np.load(ROOT/info['amplitudes_path'],mmap_mode='r'),
                            np.load(ROOT/info['relative_times_path'],mmap_mode='r'))
                if len(cache)>2:cache.popitem(last=False)
            x,t=cache[key];a=int(r['valid_frame_start']);b=int(r['valid_frame_stop'])
            assert b-a==int(r['frame_count'])
            times=np.asarray(t[a:b],dtype=np.float64)
            yield dict(split=r['split'],y=['W','S','J','T','G','F'].index(r['activity']),
                group=r['subject'],recording=r['recording_group_id'],id=r['window_id'],
                x=np.asarray(x[a:b],dtype=np.float64),t=times-times[0],native_time=True)


def describe(a):
    a=np.asarray(a,dtype=float)
    assert len(a)>0 and np.isfinite(a).all()
    return dict(n=len(a),median=float(np.median(a)),mean=float(np.mean(a)),
                p05=float(np.quantile(a,.05)),p95=float(np.quantile(a,.95)),max=float(a.max()))


def correlation(z):
    if len(z)<3:return None
    a=z[:-1]-z[:-1].mean(0);b=z[1:]-z[1:].mean(0)
    denom=np.sqrt(np.sum(a*a)*np.sum(b*b))
    return float(np.sum(a*b)/denom) if denom>1e-20 else None


def extract(name):
    print('EXTRACT',name,flush=True)
    meta=[];means=[];stds=[];diffmeans=[];diffstds=[];timing=[]
    total=None;squared=None;count=0
    train_name='source_train' if name=='NFS-Fi' else 'train'
    val_name='target_val' if name=='NFS-Fi' else 'validation'
    for r in records(name):
        x=r['x'];t=r['t'];dt=np.diff(t)
        assert len(x)==len(t)>=2 and np.isfinite(x).all() and np.isfinite(t).all() and np.all(dt>=0),r['id']
        assert t[0]==0 and dt.sum()>0
        mean=x.mean(0);sd=x.std(0);dx=np.diff(x,axis=0);positive=dt[dt>0]
        means.append(mean);stds.append(sd);diffmeans.append(dx.mean(0));diffstds.append(dx.std(0))
        timing.append([t[-1],len(x),positive.mean(),positive.std(),np.median(positive),positive.max(),positive.std()/positive.mean()])
        meta.append({k:r[k] for k in ['split','y','group','recording','id','native_time']})
        if r['split']==train_name:
            if total is None:total=np.zeros(x.shape[1]);squared=total.copy()
            count+=len(x);total+=x.sum(0);squared+=(x*x).sum(0)
    mean=total/count;scale=np.sqrt(np.maximum(squared/count-mean*mean,1e-12))
    d=dict(mean=np.array(means),std=np.array(stds),difference_mean=np.array(diffmeans),
           difference_std=np.array(diffstds),timing=np.array(timing),mu=mean,scale=scale,
           meta=meta,train_split=train_name,val_split=val_name)
    d['variance']=np.mean((d['std']/scale)**2,axis=1)
    step=np.mean((d['difference_std']**2+d['difference_mean']**2)/(scale**2),axis=1)
    d['roughness']=step/(d['variance']+1e-12)
    split=np.array([r['split'] for r in meta]);labels=np.array([r['y'] for r in meta])
    d.update(split=split,y=labels)
    # Channels selected only by training temporal variability; no class scores.
    energy=np.mean((d['std'][split==train_name]/scale)**2,axis=0)
    channels=np.argsort(energy)[-3:][::-1]
    walk={'NFS-Fi':9,'EHUNAM':0,'WISDOM':5,'GJWiFi E1':2}[name]
    candidates=np.flatnonzero((split==val_name)&(labels==walk)&np.array([r['native_time'] for r in meta]))
    rank=lambda a:np.argsort(np.argsort(a,kind='stable'),kind='stable')/max(len(a)-1,1)
    chosen=candidates[np.argmin(abs(rank(d['timing'][candidates,0])-.5)+abs(rank(d['variance'][candidates])-.5))]
    if name=='NFS-Fi':
        prior=json.loads((ROOT/'results/nfs_fi/amplitude_diagnostics/report.json').read_text())
        chosen=next(i for i,r in enumerate(meta) if r['id']==prior['examples'][9]['id'])
        channels=np.array(prior['selected_channels_1based'])-1
    index={r['id']:i for i,r in enumerate(meta)}
    edge_dt=[];edge_change=[];lag=[];dlag=[];per_window_rho=[];native_durations=[];zero_edges=0
    for r in records(name):
        if r['split']!=val_name:continue
        i=index[r['id']];x=r['x'];t=r['t'];z=(x-mean)/scale
        if i==chosen:d['example']=dict(id=r['id'],recording=r['recording'],x=x.copy(),t=t.copy(),channels=channels.tolist())
        original_lag=correlation(z);change_lag=correlation(np.diff(z,axis=0))
        if original_lag is not None:lag.append(original_lag)
        if change_lag is not None:dlag.append(change_lag)
        if not r['native_time']:continue
        dt=np.diff(t);change=np.sqrt(np.mean(np.diff(z,axis=0)**2,axis=1));positive=dt>0
        zero_edges+=int((~positive).sum())
        edge_dt.append(dt[positive]);edge_change.append(change[positive]);native_durations.append(t[-1])
        if positive.sum()>=3 and np.ptp(dt[positive])>0 and np.ptp(change[positive])>0:
            per_window_rho.append(float(spearmanr(dt[positive],change[positive]).correlation))
    d.update(dt=np.concatenate(edge_dt),change=np.concatenate(edge_change),lag=np.array(lag),difference_lag=np.array(dlag))
    valid=split==val_name
    rho=float(spearmanr(d['dt'],d['change']).correlation)
    d['stats']=dict(dataset=name,analysis_train_windows=int((split==train_name).sum()),
        analysis_validation_windows=int(valid.sum()),channels=len(mean),
        positive_native_packet_interval_ms=describe(d['dt']*1000),
        window_duration_seconds=describe(d['timing'][valid,0]),packet_count=describe(d['timing'][valid,1]),
        temporal_variance_in_train_sd=describe(d['variance'][valid]),
        step_energy_to_within_window_variance=describe(d['roughness'][valid]),
        amplitude_lag1=describe(d['lag']),difference_lag1=describe(d['difference_lag']),
        spearman_dt_vs_step_rms=rho,median_within_window_spearman=float(np.median(per_window_rho)),
        native_validation_windows=len(native_durations),excluded_zero_intervals=zero_edges,
        amplitude_lag_undefined_windows=int(valid.sum())-len(lag),difference_lag_undefined_windows=int(valid.sum())-len(dlag),
        selected_walking_id=d['example']['id'],selected_channels_1based=(channels+1).tolist())
    arrays={k:d[k] for k in ['mean','std','difference_mean','difference_std','timing','y','split','mu','scale','variance','roughness','lag','difference_lag']}
    arrays['ids']=np.array([r['id'] for r in meta])
    np.savez_compressed(OUT/(name.replace(' ','_')+'_features.npz'),**arrays)
    print('STATISTICS',json.dumps(d['stats']),flush=True)
    return d


def probes(name,d):
    features=dict(mean=d['mean'],std=d['std'],mean_std=np.c_[d['mean'],d['std']],
                  difference_mean_std=np.c_[d['difference_mean'],d['difference_std']],timing_only=d['timing'])
    protocols=([('source_train','source_val'),('source_train','target_val'),('target_train','target_val')]
               if name=='NFS-Fi' else [('train','validation')])
    rows=[]
    for feature,x in features.items():
        fitted={}
        for train,val in protocols:
            tr=d['split']==train;va=d['split']==val
            if train not in fitted:
                model=ExtraTreesClassifier(n_estimators=128,min_samples_leaf=2,max_features='sqrt',
                    class_weight='balanced',random_state=42,n_jobs=2)
                model.fit(x[tr],d['y'][tr]);fitted[train]=model
            pred=fitted[train].predict(x[va])
            row=dict(dataset=name,features=feature,train_split=train,validation_split=val,
                train_n=int(tr.sum()),validation_n=int(va.sum()),classes=10 if name=='NFS-Fi' else 6,
                accuracy=float(accuracy_score(d['y'][va],pred)),
                macro_f1=float(f1_score(d['y'][va],pred,labels=np.arange(10 if name=='NFS-Fi' else 6),average='macro',zero_division=0)))
            rows.append(row);print('PROBE',json.dumps(row),flush=True)
    return rows


def savefig(fig,name):
    fig.savefig(FIG/(name+'.pdf'));plt.close(fig)


def ecdf(ax,a,label,color):
    a=np.sort(a);ix=np.unique(np.linspace(0,len(a)-1,min(5000,len(a))).astype(int))
    ax.plot(a[ix],(ix+1)/len(a),label=label,color=color,linewidth=1.4)


def plots(data,probe_rows):
    fig,axes=plt.subplots(4,2,figsize=(16/2.54,23/2.54),layout='constrained')
    for row,(name,d) in enumerate(data.items()):
        e=d['example'];a=e['x'];t=e['t'];channels=e['channels']
        sd=a.std(0);z=np.divide(a-a.mean(0),sd,out=np.zeros_like(a),where=sd>1e-8)
        for col,values in enumerate([a,z]):
            ax=axes[row,col]
            for channel in channels:ax.plot(t,values[:,channel],linewidth=.8)
            ax.set(title=name,xlim=(0,t[-1]*1.03),xlabel='Zeit in s',
                   ylabel='Amplitude' if col==0 else 'Z-Score')
            ax.grid(alpha=.2)
    fig.suptitle('Gehen: gleiche Pakete je Zeile\nLinks: vorhandene Skala, rechts: Z-Score')
    savefig(fig,'walking_amplitudes')

    fig,axes=plt.subplots(2,2,figsize=(16/2.54,16/2.54),layout='constrained')
    for name,d in data.items():
        color=COLORS[DATASETS.index(name)]
        ecdf(axes[0,0],d['dt']*1000,name,color)
        ecdf(axes[0,1],d['timing'][d['split']==d['val_split'],0],name,color)
        ecdf(axes[1,0],d['lag'],name,color)
        ecdf(axes[1,1],d['difference_lag'],name,color)
    specs=[('Paketabstand in ms',True),('Fensterdauer in s',True),
           ('Amplitude: Lag-1-Korrelation',False),('Differenzen: Lag-1-Korrelation',False)]
    for ax,(label,log) in zip(axes.flat,specs):
        ax.set_xlabel(label);ax.set_ylabel(cm('Kumulierter Anteil'));ax.grid(alpha=.2)
        if log:ax.set_xscale('log')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=2,bbox_to_anchor=(.5,1),frameon=False)
    fig.get_layout_engine().set(rect=(0,0,.97,.90))
    savefig(fig,'sampling_and_dynamics')

    protocols=[('NFS-Fi','source_train','source_val','NFS-Fi: Quelle'),
               ('NFS-Fi','target_train','target_val','NFS-Fi: Ziel 1'),
               ('EHUNAM','train','validation','EHUNAM'),('WISDOM','train','validation','WISDOM'),
               ('GJWiFi E1','train','validation','GJWiFi E1')]
    fig,ax=plt.subplots(figsize=(16/2.54,12/2.54),layout='constrained')
    for feature,offset,color,label in [('mean_std',-.16,'#2378a5','Amplitude: Mittelwert + SD'),
                ('difference_mean_std',.16,'#c9652a',cm('Änderungen: Mittelwert + SD'))]:
        vals=[next(r['macro_f1']*100 for r in probe_rows if
            (r['dataset'],r['train_split'],r['validation_split'],r['features'])==(name,tr,va,feature))
            for name,tr,va,_ in protocols]
        ax.barh(np.arange(5)+offset,vals,height=.29,color=color,label=label)
        for y,v in zip(np.arange(5)+offset,vals):ax.text(v+1,y,f'{v:.1f}',va='center',fontsize=12)
    ax.set_yticks(np.arange(5),[r[3] for r in protocols]);ax.invert_yaxis()
    ax.set(xlim=(0,110),xlabel='Validierungs-Macro-F1 in %')
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.01),frameon=False)
    ax.grid(axis='x',alpha=.2)
    savefig(fig,'static_amplitude_information')


def main():
    global NFS_BUNDLE
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'serif','font.serif':['cmr10'],'mathtext.fontset':'cm',
        'font.size':12,'axes.labelsize':12,'axes.titlesize':12,'legend.fontsize':12,
        'xtick.labelsize':12,'ytick.labelsize':12,'figure.titlesize':12,
        'axes.formatter.use_mathtext':True,'axes.unicode_minus':False,'pdf.fonttype':42})
    for p in [Path(__file__).resolve(),EH_PATH,ROOT/'data/processed/ehunam/recordings_manifest.csv',
              ROOT/'results/nfs_fi/overnight_mean_time/target_01/splits.json',
              ROOT/'scripts/compare_wisdom_gjwifi_time_amplitude.py',
              ROOT/'data/processed/wisdom/original_code_50x50/manifest.json',
              ROOT/'data/manifests/gjwifi/paper_6class/losocv/environment_1/fold_test_subject_01.csv']:
        track(p)
    base.OUT=OUT/'nfs_data_verification';NFS_BUNDLE=base.load_bundle()
    data={};all_probes=[]
    for name in DATASETS:
        d=extract(name)
        if name=='NFS-Fi':NFS_BUNDLE=None
        data[name]=d
        all_probes+=probes(name,d)
        save('partial_statistics.json',{k:v['stats'] for k,v in data.items()})
    plots(data,all_probes)
    save('statistics.json',{k:v['stats'] for k,v in data.items()})
    save('provenance.json',dict(source_sha256=SOURCE_FILES,
        scale='Analysis only: per-channel pooled training packet mean/std. Does not change model preprocessing. Per-window zscore only in walking plot right column.',
        evaluation='Only existing train/validation windows enter diagnostics/probes. NFS loader verifies complete MAT arrays, but test windows excluded from calculations.',
        native_times='Gap statistics/correlation use measured positive intervals only. GJWiFi reconstructed-time windows excluded there, included in other window statistics.',
        warning='Different CSI representations, filtering, label sets, split protocols and window lengths. Not a controlled cross-dataset accuracy benchmark or causal explanation of CfC advantage.',
        probes='Fixed ExtraTrees128, min_leaf2, sqrt features, balanced, seed42,2CPU threads; no hyperparameter search or neural training. Classifier sees aggregates, not full sequences. Difference construction uses local packet order; delta mean/std exclude the artificial initial zero.'))
    with (OUT/'static_probes.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(all_probes[0]));writer.writeheader();writer.writerows(all_probes)
    print('COMPLETED',OUT,FIG,flush=True)


if __name__=='__main__':main()
