"""Train/validation amplitude plots and fixed static probes; PDF only, no test inference."""
import csv
import json
import os

os.environ.setdefault('MPLCONFIGDIR','/tmp/nfsfi-amplitude-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score,f1_score

import run_nfsfi_validation_comparison as base

ROOT=base.ROOT
OUT=ROOT/'results/nfs_fi/amplitude_diagnostics'
FIG=ROOT/'figures/nfs_fi/amplitude_diagnostics'
NAMES=['Push/Pull','Sweeping','Drawing Circle','Zig/Zag','Phone Typing',
       'Handshaking','Bending','Jumping','Rotating','Walking']


def ranks(x):
    return np.argsort(np.argsort(x,kind='stable'),kind='stable')/max(len(x)-1,1)


def main():
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'serif','font.serif':['cmr10'],'mathtext.fontset':'cm',
        'font.size':12,'axes.labelsize':12,'axes.titlesize':12,'xtick.labelsize':12,
        'ytick.labelsize':12,'figure.titlesize':12,'axes.formatter.use_mathtext':True,
        'axes.unicode_minus':False,'pdf.fonttype':42})
    base.OUT=OUT
    x,dt,lengths,labels,lookup=base.load_bundle()
    splits=json.loads((ROOT/'results/nfs_fi/overnight_mean_time/target_01/splits.json').read_text())
    groups={k:np.array([lookup[r['id']] for r in splits[k]]) for k in
            ['source_train','source_val','target_train','target_val']}
    visible=np.unique(np.concatenate(list(groups.values())))
    means=np.zeros((len(x),117));stds=np.zeros_like(means)
    total=np.zeros(117);squares=np.zeros(117);count=0
    training=set(groups['source_train'])
    for i in visible:
        a=x[i,:lengths[i],19:136].astype(np.float64)
        means[i]=a.mean(0);stds[i]=a.std(0)
        if i in training:total+=a.sum(0);squares+=(a*a).sum(0);count+=len(a)
    mu=total/count;sd=np.sqrt(np.maximum(squares/count-mu*mu,1e-12))
    energy=np.mean((stds[groups['source_train']]/sd)**2,axis=0)
    channels=np.argsort(energy)[-3:][::-1]
    examples=[]
    for label in range(10):
        candidates=groups['target_val'][labels[groups['target_val']]==label]
        durations=np.array([dt[i,:lengths[i]].sum() for i in candidates])
        variation=np.mean((stds[candidates]/sd)**2,axis=1)
        chosen=candidates[np.argmin(np.abs(ranks(durations)-.5)+np.abs(ranks(variation)-.5))]
        record=next(r for r in splits['target_val'] if lookup[r['id']]==chosen)
        a=x[chosen,:lengths[chosen],19:136].copy()
        z=(a-mu)/sd;z-=z.mean(0,keepdims=True)
        examples.append(dict(id=record['id'],label=label,amplitude=z[:,channels],
            times=np.cumsum(dt[chosen,:lengths[chosen]],dtype=np.float64),packets=int(lengths[chosen])))
    # All further models and plots use only the four visible train/validation sets.
    del x,dt
    fig,axes=plt.subplots(5,2,figsize=(16/2.54,24/2.54),sharex=True,sharey=True,layout='constrained')
    fig.get_layout_engine().set(rect=(0,0,1,.93),hspace=.04,wspace=.03)
    for ax,example in zip(axes.flat,examples):
        for j,channel in enumerate(channels):
            ax.plot(example['times'],example['amplitude'][:,j],marker='.',markersize=2,
                    linewidth=.8,label=f'SC {channel+1}')
        ax.set_title(f'{NAMES[example["label"]]} ({example["packets"]} Pakete)')
        ax.set_xlim(0,2);ax.grid(alpha=.2)
    for ax in axes[-1]:ax.set_xlabel('Zeit in s')
    for ax in axes[:,0]:ax.set_ylabel('Amplitude\nin Trainings-SD')
    fig.suptitle(r'NFS-Fi: zentrierte Amplitudenverl$\ddot{\mathrm{a}}$ufe',y=.995)
    handles,texts=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,texts,ncol=3,loc='upper center',bbox_to_anchor=(.5,.975),frameon=False)
    fig.savefig(FIG/'activity_amplitude_examples.pdf');plt.close(fig)

    zmeans=(means-mu)/sd;zstds=stds/sd
    for group in ['source_val','target_val']:
        ids=groups[group]
        centers=[np.array([np.median(values[ids[labels[ids]==label]],axis=0) for label in range(10)])
                 for values in [zmeans,zstds]]
        fig,axes=plt.subplots(1,2,figsize=(16/2.54,12/2.54),sharey=True,layout='constrained')
        for col,(values,title) in enumerate(zip(centers,['Amplitudenmittelwert','Zeitliche Standardabweichung'])):
            limit=float(np.max(np.abs(values))) if col==0 else float(values.max())
            image=axes[col].imshow(values,aspect='auto',origin='upper',interpolation='nearest',
                cmap='RdBu_r' if col==0 else 'viridis',vmin=-limit if col==0 else 0,vmax=limit,
                extent=(.5,117.5,9.5,-.5))
            axes[col].set(title=title,xlabel='Subcarrierindex')
            fig.colorbar(image,ax=axes[col],orientation='horizontal',label='Trainings-SD',fraction=.07,pad=.12)
        axes[0].set_yticks(range(10),NAMES)
        fig.suptitle(f'NFS-Fi: {"Quellvalidierung" if group=="source_val" else "Zielvalidierung"} ({len(ids)} Sequenzen)')
        fig.savefig(FIG/f'{group}_class_amplitude_profiles.pdf');plt.close(fig)

    features={'mean':means,'std':stds,'mean+std':np.c_[means,stds]}
    results=[]
    for name,values in features.items():
        for train_group,evaluation_groups in [('source_train',['source_val','target_val']),('target_train',['target_val'])]:
            train_ids=groups[train_group]
            model=ExtraTreesClassifier(n_estimators=128,min_samples_leaf=2,max_features='sqrt',
                class_weight='balanced',random_state=42,n_jobs=2)
            model.fit(values[train_ids],labels[train_ids])
            for group in evaluation_groups:
                ids=groups[group];pred=model.predict(values[ids])
                result=dict(features=name,training=train_group,evaluation=group,train_n=len(train_ids),eval_n=len(ids),
                    accuracy=float(accuracy_score(labels[ids],pred)),
                    macro_f1=float(f1_score(labels[ids],pred,labels=range(10),average='macro',zero_division=0)))
                results.append(result);print(json.dumps(result),flush=True)
    base.save(OUT/'report.json',dict(results=results,amplitude_columns=[19,136],
        representation='Official domain-minmax normalized amplitude of conjugate CSI-stream product,117 subcarriers; not raw single-antenna amplitude',
        normalization='Additional plot scale: pooled source-training packet mean/std only; traces centered per sequence for display',
        selected_channels_1based=(channels+1).tolist(),channel_selection='Largest source-training standardized temporal variance',
        example_selection='Per class, target-validation sequence near median duration and temporal variance by rank; no test examples',
        examples=[dict(id=e['id'],label=e['label'],packets=e['packets']) for e in examples],
        plots='Class profiles are class medians over validation sequences; no smoothing or interpolation',
        probes='Fixed ExtraTrees128, min_leaf2, sqrt features, balanced weights, seed42, no tuning; only mean/std, no RSSI/phase/time/packet count/order',
        limitations='Exploratory train/validation only, small target validation60, original normalization before split retained. Separability is not proof of cross-person/general HAR recognition.'))
    with (OUT/'validation_probes.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    print('PDFs:',FIG,flush=True)


if __name__=='__main__':main()
