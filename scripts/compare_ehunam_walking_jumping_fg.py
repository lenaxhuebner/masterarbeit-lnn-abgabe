"""Check receiver-specific W/J errors and create matched F/G PDF heatmaps."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/ehunam-walking-jumping-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from compare_ehunam_subjects_fg import dataset, sha, read_csv, save
from src.data.ehunam.preprocessing import processed_recording_paths
from evaluate_gjwifi_packet_loss import _write_csv

OUT = ROOT / 'results/ehunam/walking_jumping_fg'
FIG = ROOT / 'figures/ehunam/walking_jumping_fg'
OLD = ROOT / 'results/ehunam/subject_fg_amplitudes'
CLASSES = ['W', 'S', 'J', 'T', 'G', 'F']


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    runs=json.loads((OLD/'protocol.json').read_text())['inference_runs']
    save(OUT/'protocol.json',dict(runs=runs,subjects=['f','g'],activities=['W','J'],set='06',
         receivers=[1,2,3,4],seeds=[1,2,3],source_sha256=sha(__file__),
         selection='Evaluate all receivers, select highest mean dense-CfC G W-to-J/J-to-W confusion rate, equal class/seed weight; tie lower receiver ID. Test-based exploratory receiver selection, no signal-based selection.',
         windows='Same common chronological indices for all four panels, quantiles.17/.5/.83. Middle window on first PDF page, early/late on pages2/3. Not selected on individual mistakes or amplitude.',
         normalization='Own fold training standardization for model input, common color limits. Additional amplitude PDF before standardization. Native cleaned timestamps, active241 subcarriers; no interpolation.',
         limitations='One independent recording per person/activity/set. Three windows and four simultaneous receivers are not independent recording repetitions. Model weights and normalization differ across folds. No causal explanation of errors.'))


def infer():
    import torch
    from torch.utils.data import DataLoader,Subset
    from src.analysis.evaluate_ehunam_validation_errors import build_model_from_summary
    from src.experiments.ehunam.run import load_ehunam_experiment_dataset
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.28)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    protocol=json.loads((OUT/'protocol.json').read_text())
    started=time.monotonic(); metrics=[]
    for k,job in enumerate(protocol['runs'],1):
        s=json.loads(Path(job['summary']).read_text())
        assert sha(job['summary'])==job['summary_sha256']
        assert sha(s['checkpoint_path'])==job['checkpoint_sha256']
        bundle=load_ehunam_experiment_dataset(s['dataset_path'],seed=job['seed'],
               normalization_path=s['dataset_metadata']['normalization_path'])
        indices=[int(i) for i in bundle.test_indices if bundle.dataset.rows[i]['set']=='06' and
                 bundle.dataset.rows[i]['activity'] in ['W','J']]
        loader=DataLoader(Subset(bundle.dataset,indices),batch_size=8,shuffle=False,collate_fn=bundle.collate_fn)
        model=build_model_from_summary(s,torch.device('cuda'))
        model.load_state_dict(torch.load(s['checkpoint_path'],map_location='cpu',weights_only=True))
        model.eval(); counts={}; predictions=[]
        with torch.no_grad():
            for batch in loader:
                pred=model(batch['signals'].cuda(),batch['delta_times'].cuda(),batch['length'].cuda()).argmax(1).cpu().numpy()
                for label,rx,p,id_ in zip(batch['label'].numpy(),batch['receiver'].numpy(),pred,batch['window_id']):
                    activity=CLASSES[int(label)]
                    counts.setdefault((int(rx),activity),np.zeros(6,dtype=np.int64))[int(p)]+=1
                    predictions.append(dict(window_id=id_,receiver=int(rx),true_activity=activity,predicted_activity=CLASSES[int(p)]))
        for (rx,c),n in counts.items():
            metrics.append(dict(model=job['model'],subject=job['subject'],seed=job['seed'],receiver=rx,
                  activity=c,samples=int(n.sum()),recall=float(n[CLASSES.index(c)]/n.sum()),
                  cross_confusion=float(n[CLASSES.index('J' if c=='W' else 'W')]/n.sum()),
                  **{f'predicted_{name}':int(v) for name,v in zip(CLASSES,n)}))
        save(OUT/f"predictions/{job['model']}_{job['subject']}_seed{job['seed']}.json",dict(summary=job['summary'],results=predictions))
        _write_csv(OUT/'receiver_metrics.csv',metrics)
        save(OUT/'status.json',dict(stage='inference',completed=k,planned=len(protocol['runs']),last=job))
        print(json.dumps(dict(event='checkpoint_complete',model=job['model'],subject=job['subject'],seed=job['seed'],windows=len(predictions))),flush=True)
        del model,bundle,loader
        torch.cuda.empty_cache()
    save(OUT/'inference_complete.json',dict(checkpoints=len(protocol['runs']),elapsed_seconds=time.monotonic()-started))


def figures():
    rows=read_csv(OUT/'receiver_metrics.csv')
    assert len(rows)==96
    rankings=[];groups=[]
    for rx in [1,2,3,4]:
        a=[r for r in rows if r['model']=='cfc' and r['subject']=='g' and int(r['receiver'])==rx]
        assert len(a)==6
        rankings.append(dict(receiver=rx,mean_g_cross_confusion=float(np.mean([float(r['cross_confusion']) for r in a]))))
    rx=max(rankings,key=lambda r:(r['mean_g_cross_confusion'],-r['receiver']))['receiver']
    for model in ['cfc','cfc_autoncp']:
        for person in ['f','g']:
            for c in ['W','J']:
                a=[r for r in rows if r['model']==model and r['subject']==person and r['activity']==c and int(r['receiver'])==rx]
                assert len(a)==3
                groups.append(dict(model=model,subject=person,activity=c,receiver=rx,
                    unique_windows=int(a[0]['samples']),recall=float(np.mean([float(r['recall']) for r in a])),
                    cross_confusion=float(np.mean([float(r['cross_confusion']) for r in a])),
                    cross_confusion_seed_values=[float(r['cross_confusion']) for r in sorted(a,key=lambda r:int(r['seed']))]))
    data={s:dataset(s) for s in ['f','g']}
    selection={}
    for s,ds in data.items():
        for c in ['W','J']:
            selection[s,c]={int(r['window_index']):i for i,r in enumerate(ds.rows) if r['subject']==s and
                            r['split']=='test' and r['activity']==c and r['set']=='06' and int(r['receiver'])==rx}
    common=sorted(set.intersection(*(set(a) for a in selection.values())))
    indices=[common[int(round(q*(len(common)-1)))] for q in [.5,.17,.83]]
    examples=[];sources=[]
    for w in indices:
        page=[]
        for s in ['f','g']:
            for c in ['W','J']:
                ds=data[s];i=selection[s,c][w];r=ds.rows[i];sample=ds[i]
                p,tp=processed_recording_paths(r['relative_path'])
                a,b=int(r['valid_frame_start']),int(r['valid_frame_stop'])
                raw=np.array(np.load(p,mmap_mode='r')[a:b])
                z=sample['signals'].numpy()
                assert np.array_equal(z,(raw-ds.normalization_mean)/ds.normalization_std)
                page.append(dict(subject=s,activity=c,window=w,raw=raw,normalized=z,times=sample['times'].numpy()))
                sources.append(dict(subject=s,activity=c,window_id=r['window_id'],recording_group_id=r['recording_group_id'],
                                    normalization_path=str(ds.normalization_path),normalization_sha256=sha(ds.normalization_path)))
        examples.append(page)
    plt.rcParams.update({'font.family':'serif','font.serif':['cmr10'],'font.size':12,'axes.labelsize':12,
        'axes.titlesize':12,'xtick.labelsize':12,'ytick.labelsize':12,'mathtext.fontset':'cm',
        'axes.formatter.use_mathtext':True,'axes.unicode_minus':False,'pdf.fonttype':42})
    scales=[]
    for feature,name in [('normalized','walking_jumping_fg_model_input.pdf'),('raw','walking_jumping_fg_amplitude.pdf')]:
        v=np.concatenate([e[feature].ravel() for page in examples for e in page])
        if feature=='normalized':
            limit=float(np.quantile(np.abs(v),.99));lo,hi=-limit,limit
        else:lo,hi=map(float,np.quantile(v,[.01,.99]))
        with PdfPages(FIG/name) as pdf:
            for w,page in zip(indices,examples):
                fig,axes=plt.subplots(2,2,figsize=(16/2.54,12/2.54),sharex=True,sharey=True)
                fig.subplots_adjust(left=.15,right=.81,bottom=.14,top=.84,wspace=.14,hspace=.22)
                for ax,e in zip(axes.flat,page):
                    t=e['times'];edges=np.r_[0.,(t[:-1]+t[1:])/2,min(1.,t[-1]+(t[-1]-t[-2])/2)]
                    mesh=ax.pcolormesh(edges,np.arange(242)+.5,e[feature].T,shading='flat',
                        cmap='RdBu_r' if feature=='normalized' else 'viridis',vmin=lo,vmax=hi,rasterized=True)
                    ax.set(xlim=(0,1),ylim=(.5,241.5),xticks=[0,.5,1],yticks=[1,121,241])
                    ax.set_xticklabels(['0','0,5','1'])
                    if e['subject']=='f':ax.set_title('Gehen' if e['activity']=='W' else 'Springen')
                    if e['activity']=='W':ax.set_ylabel(f"Person {e['subject'].upper()}\nSubtr"+r'$\ddot{a}$'+'gerindex')
                fig.suptitle(f'Set 06, Empfänger {rx}, Ausschnitt {w} bis {w+1} s'.replace('ä',r'$\ddot{a}$'),y=.96,fontsize=12)
                fig.supxlabel('Zeit seit Fensterbeginn in s',y=.025,fontsize=12)
                cax=fig.add_axes([.845,.20,.024,.57]);cb=fig.colorbar(mesh,cax=cax)
                cb.set_label('Standardisierte Amplitude' if feature=='normalized' else 'CSI-Amplitude')
                pdf.savefig(fig);plt.close(fig)
        scales.append(dict(file=str((FIG/name).relative_to(ROOT)),vmin=lo,vmax=hi,pages=3))
    save(OUT/'comparison_summary.json',dict(receiver=rx,receiver_selection=rankings,groups=groups,
        window_indices_page_order=indices,scales=scales,sources=sources,
        inference_scope='Only W/J test windows, set06, selected receiver; mean of three seeds. Cross confusion is conditional rate to the OTHER activity. Not full Macro-F1.',
        limitations='Receiver chosen using test confusion; exploratory, no independent repetition. No amplitude-dependent window choice. Fold-normalization and checkpoint differ across people.'))
    _write_csv(OUT/'selected_receiver_summary.csv',[{k:v for k,v in r.items() if k!='cross_confusion_seed_values'} for r in groups])
    save(OUT/'status.json',dict(stage='completed',receiver=rx,window_indices=indices,checkpoints=12))
    print(json.dumps(dict(receiver=rx,window_indices=indices,groups=groups)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plots-only',action='store_true');args=parser.parse_args()
    try:
        if not args.plots_only:prepare();infer()
        figures()
    except Exception as exc:
        save(OUT/'status.json',dict(stage='failed',error=repr(exc)))
        raise
