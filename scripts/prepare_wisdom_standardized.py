"""Per-window/channel population z-score, matching the NFS-Fi feature control."""
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'data/processed/wisdom/original_code_50x50'
DATA=ROOT/'data/processed/wisdom/window_zscore_50x50'
OUT=ROOT/'results/wisdom/window_zscore_seed1'
FIG=ROOT/'figures/wisdom/window_zscore'
EPSILON=1e-8


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)


def standardize(x):
    a=np.asarray(x,dtype=np.float64)
    mean=a.mean(axis=-2,keepdims=True);sd=a.std(axis=-2,keepdims=True)
    variable=sd>EPSILON
    z=np.divide(a-mean,sd,out=np.zeros_like(a),where=variable)
    return z.astype(np.float32),variable[...,0,:]


def prepare():
    DATA.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    source_manifest=SOURCE/'manifest.json'
    if (DATA/'manifest.json').exists():
        manifest=json.loads((DATA/'manifest.json').read_text())
        assert manifest['normalization']['source_manifest_sha256']==digest(source_manifest)
        for name,info in manifest['artifacts'].items():assert digest(DATA/name)==info['sha256']
        return manifest
    manifest=json.loads(source_manifest.read_text())
    checks={};artifacts={}
    for split in ['train','validation','test']:
        source=np.load(SOURCE/f'{split}_x.npy',mmap_mode='r')
        assert source.shape[1:]==(50,50)
        tmp=DATA/f'{split}_x.npy.tmp'
        target=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=source.shape)
        maxmean=maxsd=0.;constant=0
        for start in range(0,len(source),256):
            a=np.asarray(source[start:start+256],dtype=np.float64)
            z,variable=standardize(a);target[start:start+len(a)]=z
            check=z.astype(np.float64)
            maxmean=max(maxmean,float(abs(check.mean(1)).max()))
            if variable.any():maxsd=max(maxsd,float(abs(check.std(1)[variable]-1).max()))
            constant+=int((~variable).sum())
            assert np.isfinite(z).all() and np.all(z[~np.broadcast_to(variable[:,None,:],z.shape)]==0)
        assert maxmean<1e-5 and maxsd<1e-5
        target.flush();del target;tmp.replace(DATA/f'{split}_x.npy')
        for suffix in ['y.npy','provenance.npz']:
            name=f'{split}_{suffix}'
            # Replace this variant's link, preserving shared source metadata.
            tmp=DATA/(name+'.tmp');shutil.copyfile(SOURCE/name,tmp)
            tmp.replace(DATA/name)
            assert digest(SOURCE/name)==digest(DATA/name)
        checks[split]={'windows':len(source),'max_abs_channel_mean':maxmean,
                       'max_abs_variable_channel_std_minus_one':maxsd,
                       'constant_window_channels_zeroed':constant,'labels_and_provenance_byte_identical':True}
        for name in [f'{split}_x.npy',f'{split}_y.npy',f'{split}_provenance.npz']:
            artifacts[name]={'bytes':(DATA/name).stat().st_size,'sha256':digest(DATA/name)}
    # Independently test invariance to positive affine amplitude transformations.
    a=np.load(SOURCE/'train_x.npy',mmap_mode='r')[:32].astype(np.float64)
    gain=np.linspace(.5,2,50)[None,None,:];offset=np.linspace(-3,3,50)[None,None,:]
    baseline,_=standardize(a);changed,_=standardize(a*gain+offset)
    error=float(np.max(abs(baseline-changed)));assert error<1e-5
    manifest['protocol']='Original 50x50 windows and split; per-window/channel z-score after original clipping'
    manifest['artifacts']=artifacts
    manifest['normalization']={'mode':'amplitude_sequence_zscore','epsilon':EPSILON,
        'source_manifest_sha256':digest(source_manifest),'source_data_dir':str(SOURCE),
        'axis':'50 packets within each own window, separately for each of 50 channels',
        'std':'population (ddof=0); std<=1e-8 gives all zeros','fitted_global_statistics':False,
        'labels_used':False,'timestamps_and_packet_order':'unchanged',
        'original_clipping':'Retained; original percentile used full dataset before split',
        'causality':'Offline full-window statistics; not online packet-causal'}
    manifest['standardization_checks']=checks
    manifest['positive_affine_invariance_max_abs_error']=error
    save(DATA/'manifest.json',manifest)
    save(OUT/'preparation_checks.json',dict(splits=checks,positive_affine_invariance_max_abs_error=error,
                                         data_dir=str(DATA),normalization=manifest['normalization']))
    return manifest


def plots():
    os.environ.setdefault('MPLCONFIGDIR','/tmp/wisdom-standardized-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True,exist_ok=True)
    size=12*72/72.27
    plt.rcParams.update({'font.family':'serif','font.serif':['cmr10'],'mathtext.fontset':'cm',
        'font.size':size,'axes.labelsize':size,'axes.titlesize':size,'xtick.labelsize':size,
        'ytick.labelsize':size,'axes.formatter.use_mathtext':True,'axes.unicode_minus':False,'pdf.fonttype':42})
    train=np.load(SOURCE/'train_x.npy',mmap_mode='r')
    # Channel selection from training only; no validation outcomes are used.
    energy=np.mean(np.var(train.astype(np.float64),axis=1),axis=0)
    channels=np.argsort(energy)[-3:][::-1]
    raw=np.load(SOURCE/'validation_x.npy',mmap_mode='r')
    z=np.load(DATA/'validation_x.npy',mmap_mode='r')
    y=np.load(SOURCE/'validation_y.npy').argmax(1)
    with np.load(SOURCE/'validation_provenance.npz') as p:
        times=p['local_timestamp_us'].copy();ids=p['window_id'].copy()
    dur=(times[:,-1]-times[:,0])/1e6
    names=['Leerer Raum','Stehen','Sitzen','Aufstehen/Hinsetzen','Springen','Gehen']
    examples=[]
    for label in range(6):
        ix=np.flatnonzero(y==label);i=int(ix[np.argmin(abs(dur[ix]-np.median(dur[ix])))])
        examples.append(i)
        np.testing.assert_allclose(z[i],standardize(raw[i])[0],atol=1e-7,rtol=1e-6)
    fig,axes=plt.subplots(6,2,figsize=(15/2.54,23/2.54),sharex=True,sharey='col')
    fig.subplots_adjust(left=.16,right=.98,bottom=.075,top=.94,wspace=.4,hspace=.67)
    for row,i in enumerate(examples):
        t=(times[i]-times[i,0])/1e6
        for col,a in enumerate([raw,z]):
            for channel in channels:axes[row,col].plot(t,a[i,:,channel],lw=.75)
            axes[row,col].grid(alpha=.2)
        axes[row,0].set_title(names[row],loc='left',pad=2)
    fig.text(.35,.975,'Original-Amplitude',ha='center',va='top')
    fig.text(.8,.975,'Fenster-Z-Score',ha='center',va='top')
    fig.text(.025,.54,'Amplitude',rotation=90,va='center')
    fig.text(.535,.54,'Z-Score',rotation=90,va='center')
    fig.supxlabel('Zeit in s',y=.015,fontsize=size)
    fig.savefig(FIG/'wisdom_amplitude_before_after_zscore.pdf');plt.close(fig)
    # All validation windows: show what is removed, without training a classifier.
    fig,axes=plt.subplots(1,2,figsize=(15/2.54,7.5/2.54))
    fig.subplots_adjust(left=.12,right=.98,bottom=.25,top=.86,wspace=.4)
    means=raw.mean(1).mean(1);normmeans=z.mean(1).mean(1)
    stds=raw.std(1).mean(1);normstds=z.std(1).mean(1)
    axes[0].scatter(means,normmeans,s=5,alpha=.3)
    axes[0].set(xlabel='Mittlere Kanalamplitude vorher',ylabel='Nachher',ylim=(-.1,.1),title='Fenstermittelwerte')
    axes[1].scatter(stds,normstds,s=5,alpha=.3)
    axes[1].set(xlabel='Mittlere Kanalstreuung vorher',ylabel='Nachher',ylim=(0,1.1),title='Fensterstreuungen')
    for ax in axes:ax.grid(alpha=.2)
    fig.savefig(FIG/'wisdom_standardization_check.pdf');plt.close(fig)
    save(OUT/'plot_provenance.json',dict(split='validation',window_ids=[int(ids[i]) for i in examples],
        class_order=names,channels_zero_based=channels.tolist(),width_cm=15,font='Computer Modern Roman',
        font_size_tex_pt=12,png_created=False,model_training=False))


if __name__=='__main__':
    result=prepare();plots();print(json.dumps(result['standardization_checks'],indent=2))
