"""PDF-only exploratory F/G amplitude audit with matched set06/receiver1."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('MPLCONFIGDIR', '/tmp/ehunam-fg-mpl')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from src.data.ehunam.dataset import EHUNAMWindowDataset
from src.data.ehunam.normalization import normalization_path_for_manifest
from src.data.ehunam.preprocessing import processed_recording_paths

OUT = ROOT / 'results/ehunam/subject_fg_amplitudes'
FIG = ROOT / 'figures/ehunam/subject_fg_amplitudes'
CONF = ROOT / 'figures/ehunam/confusion_matrices/final_mlp_cfc'


def read_csv(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest(subject):
    return ROOT / f'data/manifests/ehunam/loso/fold_test_{subject}.csv'


def dataset(subject):
    return EHUNAMWindowDataset(manifest(subject), require_processed=True,
        normalization_path=normalization_path_for_manifest(manifest(subject)), require_normalization=True)


def draw(examples, normalized):
    values = [e['normalized'] if normalized else e['raw'] for e in examples]
    all_values = np.concatenate([v.ravel() for v in values])
    if normalized:
        limit = float(np.quantile(np.abs(all_values), .99))
        vmin, vmax = -limit, limit
    else:
        vmin, vmax = map(float, np.quantile(all_values, [.01, .99]))
    fig, axes = plt.subplots(2, 3, figsize=(16/2.54, 11/2.54), sharex=True, sharey=True)
    fig.subplots_adjust(left=.14, right=.86, bottom=.17, top=.89, wspace=.12, hspace=.26)
    for ax, example, x in zip(axes.flat, examples, values):
        t = example['times']
        edges = np.r_[max(0., t[0]-(t[1]-t[0])/2), (t[:-1]+t[1:])/2,
                      min(1., t[-1]+(t[-1]-t[-2])/2)]
        mesh = ax.pcolormesh(edges, np.arange(242)+.5, x.T,
            cmap='RdBu_r' if normalized else 'viridis', vmin=vmin, vmax=vmax,
            shading='flat', rasterized=True)
        ax.set(xlim=(0, 1), ylim=(.5, 241.5), xticks=[0, .5, 1], yticks=[1, 121, 241])
        ax.set_xticklabels(['0', '0,5', '1'])
        if example['subject'] == 'f':
            ax.set_title(f"{example['window_index']}--{example['window_index']+1} s")
        if ax in axes[:, 0]:
            ax.set_ylabel(f"Person {example['subject'].upper()}\nSubträgerindex".replace('ä', r'$\ddot{a}$'))
    cax = fig.add_axes([.885, .20, .024, .64])
    cb = fig.colorbar(mesh, cax=cax)
    cb.ax.tick_params(labelsize=12)
    cb.set_label('Standardisierte Amplitude' if normalized else 'CSI-Amplitude')
    fig.supxlabel('Zeit seit Fensterbeginn in s', y=.025)
    name = 'walking_fg_model_input.pdf' if normalized else 'walking_fg_amplitude.pdf'
    fig.savefig(FIG / name)
    plt.close(fig)
    return dict(file=str((FIG/name).relative_to(ROOT)), vmin=vmin, vmax=vmax,
                clipped_fraction={s: float(np.mean(np.concatenate([v.ravel() for v,e in zip(values,examples) if e['subject']==s]) < vmin)
                    + np.mean(np.concatenate([v.ravel() for v,e in zip(values,examples) if e['subject']==s]) > vmax)) for s in ['f','g']})


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'serif','font.serif':['cmr10'],'font.size':12,
        'axes.labelsize':12,'axes.titlesize':12,'xtick.labelsize':12,'ytick.labelsize':12,
        'mathtext.fontset':'cm','axes.formatter.use_mathtext':True,'axes.unicode_minus':False,
        'pdf.fonttype':42})
    metrics = {s: {r['activity']: r for r in read_csv(CONF / f'subjects/test_{s}/test_per_class_metrics.csv')} for s in ['f','g']}
    ranking = sorted([dict(activity=c, recall_f=float(metrics['f'][c]['recall']), recall_g=float(metrics['g'][c]['recall']),
                          gap=float(metrics['f'][c]['recall'])-float(metrics['g'][c]['recall'])) for c in metrics['f']], key=lambda r:-r['gap'])
    assert ranking[0]['activity']=='W'
    data = {s: dataset(s) for s in ['f','g']}
    selected = {s: {int(r['window_index']):i for i,r in enumerate(ds.rows) if
                    r['split']=='test' and r['activity']=='W' and r['set']=='06' and r['receiver']=='1'} for s,ds in data.items()}
    common = sorted(set(selected['f']) & set(selected['g']))
    # Predefined temporal quantiles, independent of signals and predictions.
    indices = [common[int(round(q*(len(common)-1)))] for q in [.17,.5,.83]]
    examples, provenance, statistics = [], [], []
    for subject, ds in data.items():
        for window in indices:
            i = selected[subject][window]
            row = ds.rows[i]
            sample = ds[i]
            path, time_path = processed_recording_paths(row['relative_path'])
            a,b = int(row['valid_frame_start']),int(row['valid_frame_stop'])
            raw = np.array(np.load(path,mmap_mode='r')[a:b])
            norm = sample['signals'].numpy()
            assert np.array_equal(norm, (raw-ds.normalization_mean)/ds.normalization_std)
            examples.append(dict(subject=subject, window_index=window, raw=raw,
                                 normalized=norm, times=sample['times'].numpy()))
            provenance.append(dict(subject=subject, window_id=row['window_id'], path=str(path),
                                   time_path=str(time_path), normalization_path=str(ds.normalization_path),
                                   normalization_sha256=sha(ds.normalization_path), sample_count=len(raw)))
        paths = sorted({r['relative_path'] for r in ds.rows if r['subject']==subject and r['activity']=='W'})
        for relative in paths:
            rows = [r for r in ds.rows if r['relative_path']==relative]
            path, tp = processed_recording_paths(relative)
            x = np.load(path,mmap_mode='r'); t=np.load(tp,mmap_mode='r')
            a=min(int(r['valid_frame_start']) for r in rows);b=max(int(r['valid_frame_stop']) for r in rows)
            x=np.asarray(x[a:b]); t=np.asarray(t[a:b]); dt=np.diff(t)
            statistics.append(dict(subject=subject,set=rows[0]['set'],receiver=int(rows[0]['receiver']),
                recording_group_id=rows[0]['recording_group_id'], relative_path=relative,
                windows=len(rows), median_amplitude=float(np.median(x)), std_amplitude=float(np.std(x)),
                median_absolute_adjacent_difference=float(np.median(np.abs(np.diff(x,axis=0)))),
                median_interval_ms=float(np.median(dt)*1000), mean_interval_ms=float(np.mean(dt)*1000)))
    plots=[draw(examples,True),draw(examples,False)]
    from scripts.evaluate_gjwifi_packet_loss import _write_csv
    _write_csv(OUT/'recording_statistics.csv',statistics)
    _write_csv(OUT/'activity_selection.csv',ranking)
    runs=[]
    for r in read_csv(CONF/'test_confusion_runs.csv'):
        if r['test_subject'] in ['f','g']:
            runs.append(dict(model='cfc',subject=r['test_subject'],seed=int(r['seed']),summary=r['summary_path']))
    root=ROOT/'results/ehunam/runs/final_mlp_cfc_autoncp_fixed_lr_loso_seed_major'
    for s in ['f','g']:
        for seed in [1,2,3]:
            candidates=[]
            for p in root.rglob(f'*_seed{seed}_*_summary.json'):
                d=json.loads(p.read_text())
                if d.get('dataset_metadata',{}).get('outer_test_subject')==s:candidates.append(p)
            assert len(candidates)==1
            runs.append(dict(model='cfc_autoncp',subject=s,seed=seed,summary=str(candidates[0])))
    for r in runs:
        d=json.loads(Path(r['summary']).read_text());r['summary_sha256']=sha(r['summary']);r['checkpoint_sha256']=sha(d['checkpoint_path'])
    save(OUT/'protocol.json',dict(activity='W',activity_selection='Largest F-minus-G recall difference in existing dense CfC pooled test confusion, exploratory test-based selection.',
        activity_ranking=ranking,matched_set='06',receiver=1,window_indices=indices,
        selection='Common chronological indices at temporal quantiles.17/.5/.83; not selected on amplitude or predictions.',
        normalization='Same active241 amplitudes and native valid frames as models. Model-input plots use each own fold training mean/std; references differ across F/G. Raw plot provides common unstandardized amplitude scale.',
        limitations='Only one independent set06 walking recording per subject. Three snippets and four receivers are correlated views, not recording repetitions. F has an extra set05 recording, G does not. No causal separation of person/recording/fold/model effects.',
        plots=plots, examples=provenance,inference_runs=runs,
        inference_scope='All walking windows in set06 receiver1, per held-out person, seeds1/2/3, both CfC models. Only conditional recall/confusion row, no full Macro-F1.',
        source_sha256=sha(__file__)))


def infer():
    import torch
    from torch.utils.data import DataLoader,Subset
    from src.analysis.evaluate_ehunam_validation_errors import build_model_from_summary
    from src.experiments.ehunam.run import load_ehunam_experiment_dataset
    from scripts.evaluate_gjwifi_packet_loss import _write_csv
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.28)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    protocol=json.loads((OUT/'protocol.json').read_text())
    save(OUT/'inference_status.json',dict(stage='running',pid=os.getpid()))
    rows=[];started=time.monotonic()
    for job in protocol['inference_runs']:
        s=json.loads(Path(job['summary']).read_text())
        assert sha(job['summary'])==job['summary_sha256'] and sha(s['checkpoint_path'])==job['checkpoint_sha256']
        bundle=load_ehunam_experiment_dataset(s['dataset_path'],seed=job['seed'],
            normalization_path=s['dataset_metadata']['normalization_path'])
        indices=[i for i in bundle.test_indices if bundle.dataset.rows[i]['activity']=='W' and
                 bundle.dataset.rows[i]['set']=='06' and bundle.dataset.rows[i]['receiver']=='1']
        loader=DataLoader(Subset(bundle.dataset,indices),batch_size=8,shuffle=False,collate_fn=bundle.collate_fn)
        model=build_model_from_summary(s,torch.device('cuda'))
        model.load_state_dict(torch.load(s['checkpoint_path'],map_location='cpu',weights_only=True));model.eval()
        counts=np.zeros(6,dtype=int); per_window=[]
        with torch.no_grad():
            for batch in loader:
                pred=model(batch['signals'].cuda(),batch['delta_times'].cuda(),batch['length'].cuda()).argmax(1).cpu().numpy()
                assert torch.all(batch['label']==0)
                counts+=np.bincount(pred,minlength=6)
                per_window += [dict(window_id=i,predicted_class=int(v)) for i,v in zip(batch['window_id'],pred)]
        row=dict(model=job['model'],subject=job['subject'],seed=job['seed'],samples=int(counts.sum()),
                 recall=float(counts[0]/counts.sum()),**{f'predicted_{c}':int(n) for c,n in zip(['W','S','J','T','G','F'],counts)})
        rows.append(row)
        save(OUT/f"predictions/{job['model']}_{job['subject']}_seed{job['seed']}.json",dict(summary=job['summary'],results=per_window))
        _write_csv(OUT/'matched_walking_metrics.csv',rows)
        print(json.dumps(row),flush=True)
        save(OUT/'inference_status.json',dict(stage='running',completed=len(rows),planned=len(protocol['inference_runs']),last=row))
        del model,bundle,loader
        torch.cuda.empty_cache()
    save(OUT/'inference_status.json',dict(stage='completed',completed=len(rows),elapsed_seconds=time.monotonic()-started))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--infer',action='store_true');args=parser.parse_args()
    if args.infer:infer()
    else:prepare()
