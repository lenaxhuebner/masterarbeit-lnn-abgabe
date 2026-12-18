"""PDF-only overview of completed NFS-Fi experiments, with explicit scopes."""
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR','/tmp/nfsfi-results-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results/nfs_fi'
FIG=ROOT/'figures/nfs_fi/results_overview'
OUT=RESULTS/'plots'
BLUE='#2378a5';ORANGE='#c9652a';GREEN='#38835c'
SOURCES={};DATA={}


def read(relative):
    path=RESULTS/relative
    SOURCES[relative]=hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text())


def cm(text):
    for letter,base in [('ä','a'),('ö','o'),('ü','u'),('Ä','A'),('Ö','O'),('Ü','U')]:
        text=text.replace(letter,r'$\ddot{\mathrm{'+base+r'}}$')
    return text.replace('ß','ss').replace('–','-').replace('±','+/-')


def setup():
    FIG.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'serif','font.serif':['cmr10'],'mathtext.fontset':'cm',
        'font.size':12,'axes.labelsize':12,'axes.titlesize':12,'xtick.labelsize':12,
        'ytick.labelsize':12,'figure.titlesize':12,'legend.fontsize':12,
        'axes.formatter.use_mathtext':True,'axes.unicode_minus':False,'pdf.fonttype':42})


def save(fig,name,data):
    fig.savefig(FIG/(name+'.pdf'));plt.close(fig);DATA[name]=data
    print(FIG/(name+'.pdf'),flush=True)


def subjects(night):
    fig,axes=plt.subplots(1,2,figsize=(16/2.54,11/2.54),sharey=True,layout='constrained')
    values={}
    for ax,metric,title in zip(axes,['test_accuracy','test_macro_f1'],['Testaccuracy in %','Macro-F1 in %']):
        for kind,color,offset in [('gru',BLUE,-.12),('cfc',ORANGE,.12)]:
            rows=[night['per_target'][f't{t:02d}_{kind}'][metric] for t in range(1,6)]
            means=np.array([r['mean'] for r in rows])*100;sd=np.array([r['sample_std'] for r in rows])*100
            ax.errorbar(means,np.arange(5)+offset,xerr=sd,fmt='o',capsize=3,color=color,label=kind.upper() if kind=='gru' else 'CfC')
            values[kind+'_'+metric]=dict(mean_percent=means.tolist(),seed_sd_pp=sd.tolist())
        ax.set(xlabel=title,xlim=(65,100),xticks=[70,80,90,100]);ax.grid(axis='x',alpha=.2)
    axes[0].set_yticks(range(5),[f'Person {i}' for i in range(1,6)]);axes[0].invert_yaxis()
    axes[1].legend(loc='lower left')
    fig.suptitle('Mean Pooling mit echtem Zeit-Embedding\nMittelwert und SD aus drei Seeds')
    save(fig,'model_comparison_subjects',dict(values=values,scope='Five targets; seed10/11/12; error bars sample SD across seeds; target4 reduced support'))


def tuning():
    first=read('cfc_pretraining_investigation/summary.json')['results']
    second=read('cfc_regularization_investigation/summary.json')['results']
    rows=first+[r for r in second if r['name']!='seconds_lr0001']
    labels=[r'lr $10^{-3}$',r'lr $3\cdot10^{-4}$',r'lr $10^{-4}$',
        'Zeit skaliert\n' r'lr $3\cdot10^{-4}$','Zeit konstant\n' r'lr $3\cdot10^{-4}$',
        'Weight Decay 0,001\nlr $10^{-4}$','Weight Decay 0\nlr $10^{-4}$','Backbone 64\nlr $10^{-4}$']
    values=[100*(r['validation']['accuracy'] if 'validation' in r else r['val_accuracy']) for r in rows]
    fig,ax=plt.subplots(figsize=(16/2.54,14/2.54),layout='constrained')
    colors=[ORANGE]*len(rows);colors[5]=GREEN
    ax.barh(np.arange(len(rows)),values,color=colors,height=.65)
    ax.set_yticks(range(len(rows)),[cm(x) for x in labels]);ax.invert_yaxis()
    ax.set(xlabel='Quellvalidierungsaccuracy in %',xlim=(0,105));ax.grid(axis='x',alpha=.2)
    for i,v in enumerate(values):ax.text(v+1,i,f'{v:.2f}',va='center',fontsize=12)
    fig.suptitle('CfC-Hyperparameter: 50 Vortrainingsepochen\nLetzter Zustand, Seed 10')
    save(fig,'cfc_hyperparameters',dict(labels=labels,accuracy_percent=values,
        scope='Single-factor PT controls; default WD .01/backbone128; scaled/constant time at lr .0003; selected by validation loss'))


def readouts():
    locations={'gru':['validation_gru_cfc_seed10/gru','readout_comparison_seed10/gru_mean','ehunam_readout_seed10/gru_summary'],
        'cfc':['readout_comparison_seed10/cfc_last','readout_comparison_seed10/cfc_mean','ehunam_readout_seed10/cfc_summary']}
    values={}
    for kind,paths in locations.items():
        values[kind]={'pt':[],'test':[]}
        for folder in paths:
            history=read(folder+'/history.json')
            pt=min((r for r in history if r['phase']=='pretraining'),key=lambda r:r['val_loss'])
            values[kind]['pt'].append(pt['val_accuracy']*100)
            values[kind]['test'].append(read(folder+'/results.json')['test_accuracy']*100)
    fig,axes=plt.subplots(1,2,figsize=(16/2.54,10/2.54),sharey=True,layout='constrained')
    for ax,key,title in zip(axes,['pt','test'],['Quellvalidierung','Zieltest nach Anpassung']):
        for kind,color,offset in [('gru',BLUE,-.18),('cfc',ORANGE,.18)]:
            ax.bar(np.arange(3)+offset,values[kind][key],width=.34,color=color,label='GRU' if kind=='gru' else 'CfC')
        ax.set_xticks(range(3),['Letzter\nZustand','Mean','EHUNAM']);ax.set(title=title,ylim=(0,105));ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Accuracy in %');axes[1].legend(loc='lower right')
    fig.suptitle('Readout-Vergleich: Zielperson 1, Seed 10')
    save(fig,'readout_comparison',dict(values=values,scope='Mean and last have equal parameter count; EHUNAM readout adds6209 parameters; model-specific PT hyperparameters fixed'))


def time_controls(night):
    no=read('overnight_no_embedding/summary.json')
    def native(kind):return night['per_target'][f't01_{kind}']['test_accuracy']
    def control(mode):
        values=[r['result']['test_accuracy'] for r in night['results'] if r['job']['target']==1 and r['job']['time_mode']==mode]
        return dict(mean=float(np.mean(values)),sample_std=float(np.std(values,ddof=1)))
    rows=[native('gru'),no['per_model']['gru']['test_accuracy'],native('cfc'),
        no['per_model']['cfc']['test_accuracy'],control('constant_cell'),control('constant_all')]
    labels=['GRU: Embedding echt','GRU: Embedding entfernt','CfC: Embedding echt\nZellzeit echt',
        'CfC: Embedding entfernt\nZellzeit echt','CfC: Embedding echt\nZellzeit konstant',
        'CfC: Embedding konstant\nZellzeit konstant']
    fig,ax=plt.subplots(figsize=(16/2.54,12/2.54),layout='constrained')
    for i,r in enumerate(rows):
        ax.errorbar(r['mean']*100,i,xerr=r['sample_std']*100,fmt='o',capsize=3,color=BLUE if i<2 else ORANGE)
    ax.set_yticks(range(6),labels);ax.invert_yaxis();ax.set(xlim=(85,96),xlabel='Testaccuracy in %');ax.grid(axis='x',alpha=.2)
    fig.suptitle('Zeitkontrollen: Zielperson 1\nMittelwert und SD aus drei Seeds')
    save(fig,'time_controls_target1',dict(labels=labels,values=rows,scope='Three seeds per row; explicit embedding controls; direct CfC time only'))


def time_pilot():
    d=read('time_controls_multi_target/summary.json')
    labels=['GRU ohne Embedding','CfC: echte Zellzeit','CfC: konstante Zellzeit']
    values=[]
    old=read('overnight_no_embedding/summary.json')
    for target in [1,2,3]:
        row=[]
        for kind,mode in [('gru','no_embedding'),('cfc','no_embedding'),('cfc','no_embedding_constant')]:
            if target==1 and mode=='no_embedding':
                result=next(r for r in old['results'] if r['job']['seed']==10 and r['job']['model']==kind)['result']
            else:result=next(r for r in d['results'] if r['job']['target']==target and r['job']['seed']==10 and r['job']['model']==kind and r['job']['time_mode']==mode)['result']
            row.append(result['test_accuracy']*100)
        values.append(row)
    fig,ax=plt.subplots(figsize=(16/2.54,9/2.54),layout='constrained')
    for j,(label,color,marker) in enumerate(zip(labels,[BLUE,ORANGE,GREEN],['o','s','^'])):
        ax.plot([1,2,3],np.array(values)[:,j],marker=marker,color=color,label=label,linewidth=1)
    ax.set(xticks=[1,2,3],xlabel='Zielperson',ylabel='Testaccuracy in %',ylim=(80,100));ax.grid(alpha=.2)
    ax.legend(loc='lower right');fig.suptitle('Zeit-Pilot ohne Embedding: Seed 10')
    save(fig,'time_controls_pilot',dict(labels=labels,accuracy_percent=values,scope='Targets1-3, seed10 only; lines connect different target persons for visual comparison, not a temporal trend'))


def loss_curves(data,training=False):
    if training:
        definitions=[('gru_clean','GRU ohne Aug.',BLUE,'-'),('gru_augmented','GRU mit Aug.',BLUE,'--'),
            ('cfc_clean','CfC ohne Aug.',ORANGE,'-'),('cfc_augmented','CfC mit Aug.',ORANGE,'--')]
        title='Paketverlusttraining: Zielperson 1, Seed 10'
        name='packet_loss_training'
    else:
        definitions=[('gru','GRU',BLUE,'-'),('cfc_real','CfC: echte Zeit',ORANGE,'-'),
            ('cfc_constant_input','CfC: Zeit konstant',ORANGE,'--'),('cfc_constant_trained','CfC: konstant trainiert',GREEN,'-')]
        title='Paketverlust im Test: Personen 1-3, Seed 10'
        name='packet_loss_inference'
    fig,axes=plt.subplots(1,2,figsize=(16/2.54,12/2.54),sharey=True,layout='constrained')
    fig.get_layout_engine().set(rect=(0,.19,1,1))
    output={}
    for ax,pattern,title_pattern in zip(axes,['iid','block'],['Zufällige Ausfälle','Ein Ausfallblock']):
        for variant,label,color,style in definitions:
            y=[]
            for rate in [0.,.2,.5,.7,.9]:
                kind='clean' if rate==0 else pattern
                rate_key=str(rate) if training or rate!=0 else '0'
                row=data['groups'][f'{variant}_{kind}_{rate_key}']
                y.append(100*row['accuracy' if training else 'accuracy_equal_target_mean'])
            ax.plot([0,20,50,70,90],y,marker='o',markersize=3,color=color,linestyle=style,label=label)
            output[pattern+'_'+variant]=y
        ax.set(title=cm(title_pattern),xlabel='Zus. Paketverlust in %',xticks=[0,20,50,70,90],ylim=(50,100));ax.grid(alpha=.2)
    axes[0].set_ylabel('Testaccuracy in %')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=2,loc='lower center',bbox_to_anchor=(.5,.01),frameon=False)
    fig.suptitle(title)
    save(fig,name,dict(accuracy_percent=output,scope=('Single target; mean of three masks' if training else 'Equal mean of three target means, each averaging three masks'),
        retained_endpoints=True,embedding='removed',rates='Requested total packet loss, capped to retain endpoints; no interpolation'))


def augmentation_time(data):
    fig,ax=plt.subplots(figsize=(16/2.54,8/2.54),layout='constrained')
    values={}
    for pattern,color,label in [('iid',BLUE,'Zufällige Ausfälle'),('block',ORANGE,'Ein Ausfallblock')]:
        mean=[];sd=[]
        for rate in [0.,.2,.5,.7,.9]:
            kind='clean' if rate==0 else pattern
            rows=[r for r in data['results'] if r['pattern']==kind and r['rate']==rate]
            by_key={(r['variant'],r['mask_seed']):r for r in rows}
            differences=[100*(r['accuracy']-by_key[('cfc_augmented_constant_input',r['mask_seed'])]['accuracy'])
                         for r in rows if r['variant']=='cfc_augmented']
            mean.append(float(np.mean(differences)));sd.append(float(np.std(differences,ddof=1)) if len(differences)>1 else 0)
        ax.errorbar([0,20,50,70,90],mean,yerr=sd,marker='o',color=color,capsize=3,label=cm(label))
        values[pattern]=dict(mean_pp=mean,mask_sd_pp=sd)
    ax.axhline(0,color='black',linewidth=.8,linestyle='--')
    ax.set(xlabel='Zusätzlicher Paketverlust in %',ylabel='Accuracy echt - konstant\nin Prozentpunkten',xticks=[0,20,50,70,90])
    ax.set_xlabel(cm(ax.get_xlabel()));ax.grid(alpha=.2);ax.legend(loc='upper left')
    fig.suptitle('Augmentierter CfC: echte gegen konstante Zeit\nIdentische Gewichte, Zielperson 1, Seed 10')
    save(fig,'augmentation_time_effect',dict(values=values,scope='Paired mask differences; error bars SD across three loss masks, not training seeds; single clean baseline has no repetition'))


def main():
    setup()
    night=read('overnight_mean_time/summary.json')
    subjects(night);tuning();readouts();time_controls(night);time_pilot()
    loss_curves(read('packet_loss_pilot_seed10/summary.json'))
    augmented=read('packet_loss_training_target1_seed10/comparison.json')
    loss_curves(augmented,training=True);augmentation_time(augmented)
    (OUT/'manifest.json').write_text(json.dumps(dict(figures=DATA,source_sha256=SOURCES,
        font='Computer Modern Roman12pt',width_cm=16,format='PDF only',
        caveats='Exploratory inspected tests, domain normalization before split; scopes and error units differ by experiment'),indent=2)+'\n')


if __name__=='__main__':main()
