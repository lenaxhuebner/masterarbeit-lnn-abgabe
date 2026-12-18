"""Adjacent WISDOM amplitudes, first vector zero; no z-score or time division."""
import json
import os
import shutil

import numpy as np
from prepare_wisdom_standardized import ROOT,SOURCE,digest,save

DATA=ROOT/'data/processed/wisdom/amplitude_difference_50x50'
OUT=ROOT/'results/wisdom/amplitude_difference_seed1'
FIG=ROOT/'figures/wisdom/amplitude_difference'


def difference(x):
    a=np.asarray(x,dtype=np.float64)
    return np.diff(a,axis=-2,prepend=a[...,:1,:]).astype(np.float32)


def prepare():
    DATA.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    source_manifest=SOURCE/'manifest.json'
    if (DATA/'manifest.json').exists():
        m=json.loads((DATA/'manifest.json').read_text())
        assert m['feature_control']['source_manifest_sha256']==digest(source_manifest)
        for name,info in m['artifacts'].items():assert digest(DATA/name)==info['sha256']
        return m
    m=json.loads(source_manifest.read_text());checks={};artifacts={}
    for split in ['train','validation','test']:
        x=np.load(SOURCE/f'{split}_x.npy',mmap_mode='r')
        assert x.shape[1:]==(50,50)
        temp=DATA/f'{split}_x.npy.tmp'
        target=np.lib.format.open_memmap(temp,mode='w+',dtype=np.float32,shape=x.shape)
        maximum=0.;telescoping=0.
        for start in range(0,len(x),256):
            a=x[start:start+256].astype(np.float64);d=difference(a)
            assert np.isfinite(d).all() and np.all(d[:,0]==0)
            # Independent per-packet subtraction and reconstruction check.
            np.testing.assert_allclose(d[:,1:],(a[:,1:]-a[:,:-1]).astype(np.float32),rtol=0,atol=0)
            reconstructed=np.cumsum(d.astype(np.float64),axis=1)+a[:,:1]
            maximum=max(maximum,float(abs(reconstructed-a).max()))
            telescoping=max(telescoping,float(abs(d.astype(np.float64).sum(1)-(a[:,-1]-a[:,0])).max()))
            target[start:start+len(a)]=d
        assert maximum<1e-5 and telescoping<1e-5
        target.flush();del target;temp.replace(DATA/f'{split}_x.npy')
        for suffix in ['y.npy','provenance.npz']:
            name=f'{split}_{suffix}'
            # Replace this variant's link, preserving shared source metadata.
            temp=DATA/(name+'.tmp');shutil.copyfile(SOURCE/name,temp)
            temp.replace(DATA/name)
            assert digest(DATA/name)==digest(SOURCE/name)
        checks[split]=dict(windows=len(x),input_shape=[50,50],first_vector_zero=True,
            independent_adjacent_subtraction_passed=True,max_reconstruction_error=maximum,
            max_telescoping_error=telescoping,labels_and_provenance_byte_identical=True)
        for name in [f'{split}_x.npy',f'{split}_y.npy',f'{split}_provenance.npz']:
            artifacts[name]={'bytes':(DATA/name).stat().st_size,'sha256':digest(DATA/name)}
    a=np.load(SOURCE/'train_x.npy',mmap_mode='r')[:32].astype(np.float64)
    shifted=difference(a+np.linspace(-5,5,50)[None,None,:])
    error=float(abs(shifted-difference(a)).max());assert error<1e-5
    feature=dict(mode='amplitude_difference',source_data_dir=str(SOURCE),source_manifest_sha256=digest(source_manifest),
        transformation='d[0,c]=0; d[t,c]=a[t,c]-a[t-1,c], independently within each window',
        calculation_dtype='float64 subtraction then float32 storage',input_size=50,packets=50,
        division_by_delta_t=False,zscore=False,extra_channels=False,labels_used=False,fitted_statistics=False,
        timestamps_and_packet_order='unchanged',constant_offsets='removed; amplitude scaling and fluctuation size remain',
        original_clipping='Retained; original percentile used full dataset before split',
        boundary='No differences across windows or recordings; first vector0 retains original input shape',
        causality='Current and preceding amplitude only, after existing original clipping')
    m.update(protocol='Original 50x50 windows/split; adjacent amplitude differences after original clipping',
             artifacts=artifacts,feature_control=feature,difference_checks=checks)
    save(DATA/'manifest.json',m)
    save(OUT/'preparation_checks.json',dict(splits=checks,offset_invariance_max_abs_error=error,feature_control=feature))
    return m


def plots():
    os.environ.setdefault('MPLCONFIGDIR','/tmp/wisdom-difference-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True,exist_ok=True);size=12*72/72.27
    plt.rcParams.update({'font.family':'serif','font.serif':['cmr10'],'mathtext.fontset':'cm','font.size':size,
        'axes.labelsize':size,'axes.titlesize':size,'xtick.labelsize':size,'ytick.labelsize':size,
        'axes.formatter.use_mathtext':True,'axes.unicode_minus':False,'pdf.fonttype':42})
    # Exactly the same validation examples/channels as the preceding z-score plots.
    selection=json.loads((ROOT/'results/wisdom/window_zscore_seed1/plot_provenance.json').read_text())
    channels=selection['channels_zero_based']
    with np.load(SOURCE/'validation_provenance.npz') as p:
        times=p['local_timestamp_us'].copy();ids=p['window_id'].copy()
    lookup={int(w):i for i,w in enumerate(ids)}
    indices=[lookup[w] for w in selection['window_ids']]
    raw=np.load(SOURCE/'validation_x.npy',mmap_mode='r');d=np.load(DATA/'validation_x.npy',mmap_mode='r')
    fig,axes=plt.subplots(6,2,figsize=(15/2.54,23/2.54),sharex=True,sharey='col')
    fig.subplots_adjust(left=.16,right=.98,bottom=.075,top=.94,wspace=.4,hspace=.67)
    for row,i in enumerate(indices):
        np.testing.assert_array_equal(d[i],difference(raw[i]))
        t=(times[i]-times[i,0])/1e6
        for col,a in enumerate([raw,d]):
            for c in channels:axes[row,col].plot(t,a[i,:,c],lw=.75)
            axes[row,col].grid(alpha=.2)
        axes[row,0].set_title(selection['class_order'][row],loc='left',pad=2)
    fig.text(.35,.975,'Original-Amplitude',ha='center',va='top')
    fig.text(.8,.975,'Paketdifferenz',ha='center',va='top')
    fig.text(.025,.54,'Amplitude',rotation=90,va='center')
    fig.text(.535,.54,r'$a_t-a_{t-1}$',rotation=90,va='center')
    fig.supxlabel('Zeit in s',y=.015,fontsize=size)
    fig.savefig(FIG/'wisdom_amplitude_vs_difference.pdf');plt.close(fig)
    save(OUT/'plot_provenance.json',dict(**selection,representation='Adjacent differences of original amplitude, not standardized input',
        source_selection_sha256=digest(ROOT/'results/wisdom/window_zscore_seed1/plot_provenance.json')))


if __name__=='__main__':
    m=prepare();plots();print(json.dumps(m['difference_checks'],indent=2))
