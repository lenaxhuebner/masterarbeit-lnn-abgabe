"""Matched clean/augmented GRU/CfC confusion matrices; PDF only."""
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR','/tmp/nfsfi-confusion-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support

from plot_nfsfi_results import cm

ROOT=Path(__file__).resolve().parents[1]
INPUT=ROOT/'results/nfs_fi/packet_loss_training_target1_seed10/evaluation'
FIG=ROOT/'figures/nfs_fi/confusion_matrices/target1_seed10'
OUT=ROOT/'results/nfs_fi/confusion_matrices/target1_seed10'
NAMES=['Push/Pull','Sweeping','Drawing Circle','Zig/Zag','Phone Typing',
       'Handshaking','Bending','Jumping','Rotating','Walking']
VARIANTS=['gru_clean','gru_augmented','cfc_clean','cfc_augmented']
CONDITIONS=[('clean',0,[0]),('iid',50,[101,102,103]),('iid',90,[101,102,103]),
            ('block',50,[101,102,103]),('block',90,[101,102,103])]


def write_matrix(path,values):
    with path.open('w') as f:
        w=csv.writer(f);w.writerow(['true_class']+NAMES)
        for name,row in zip(NAMES,values):w.writerow([name]+row.tolist())


def main():
    plt.rcParams.update({'font.family':'serif','font.serif':['cmr10'],'mathtext.fontset':'cm',
        'font.size':12,'axes.labelsize':12,'axes.titlesize':12,'xtick.labelsize':12,
        'ytick.labelsize':12,'figure.titlesize':12,'axes.formatter.use_mathtext':True,
        'axes.unicode_minus':False,'pdf.fonttype':42})
    outputs=[];sources={}
    for pattern,rate,seeds in CONDITIONS:
        truth=None;ids=None;predictions={v:[] for v in VARIANTS}
        for seed in seeds:
            path=INPUT/f'{pattern}_{rate:02d}_m{seed}.npz'
            sources[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path) as d:
                if truth is None:truth=d['y_true'].copy();ids=d['sample_ids'].copy()
                else:
                    np.testing.assert_array_equal(truth,d['y_true']);np.testing.assert_array_equal(ids,d['sample_ids'])
                for v in VARIANTS:predictions[v].append(d[v].copy())
        support=np.bincount(truth,minlength=10)
        assert np.all(support>0)
        for variant in VARIANTS:
            counts=sum(confusion_matrix(truth,pred,labels=range(10)) for pred in predictions[variant])
            np.testing.assert_array_equal(counts.sum(1),support*len(seeds))
            normalized=counts/counts.sum(1,keepdims=True)*100
            np.testing.assert_allclose(normalized.sum(1),100)
            out=OUT/variant;figdir=FIG/variant
            out.mkdir(parents=True,exist_ok=True);figdir.mkdir(parents=True,exist_ok=True)
            name=f'{pattern}_{rate:02d}'
            write_matrix(out/(name+'_counts.csv'),counts)
            write_matrix(out/(name+'_row_percent.csv'),normalized)
            # Metrics pooled over mask repetitions, not independent recordings.
            y=np.tile(truth,len(seeds));pred=np.concatenate(predictions[variant])
            p,r,f,s=precision_recall_fscore_support(y,pred,labels=range(10),zero_division=0)
            with (out/(name+'_per_class.csv')).open('w') as file:
                writer=csv.writer(file);writer.writerow(['class','precision','recall','f1','unique_test_sequences','mask_evaluations'])
                for i,label in enumerate(NAMES):writer.writerow([label,p[i],r[i],f[i],support[i],s[i]])
            fig,ax=plt.subplots(figsize=(16/2.54,17.5/2.54),layout='constrained')
            image=ax.imshow(normalized,vmin=0,vmax=100,cmap='Blues',interpolation='nearest')
            ax.set_xticks(range(10),NAMES,rotation=55,ha='right',rotation_mode='anchor')
            ax.set_yticks(range(10),NAMES)
            ax.set_xlabel(cm('Vorhergesagte Aktivität'));ax.set_ylabel(cm('Wahre Aktivität'))
            for i in range(10):
                for j in range(10):
                    value=normalized[i,j]
                    if counts[i,j]==0:continue
                    text=r'$<1$' if value<1 else f'{value:.0f}'
                    ax.text(j,i,text,ha='center',va='center',fontsize=12,color='white' if value>=50 else 'black')
            fig.colorbar(image,ax=ax,shrink=.7,label='Anteil in %',fraction=.045,pad=.03)
            model='GRU' if variant.startswith('gru') else 'CfC'
            training='mit Verlusttraining' if variant.endswith('augmented') else 'ohne Verlusttraining'
            condition='Ohne zusätzlichen Paketverlust' if pattern=='clean' else f'{rate} % {"zufälliger Verlust" if pattern=="iid" else "Blockverlust"}'
            repetition='Zielperson 1, Seed 10' if pattern=='clean' else 'Zielperson 1, Seed 10 | Mittel aus 3 Masken'
            ax.set_title(cm(f'{model} {training}\n{condition}\n{repetition}'),pad=10)
            path=figdir/(name+'.pdf');fig.savefig(path);plt.close(fig)
            outputs.append(dict(variant=variant,pattern=pattern,rate=rate,path=str(path.relative_to(ROOT)),
                mask_repetitions=len(seeds),unique_sequences=len(truth),accuracy=float(np.trace(counts)/counts.sum())))
            print(path,flush=True)
    (OUT/'manifest.json').write_text(json.dumps(dict(outputs=outputs,source_sha256=sources,
        rows='True activities',columns='Predicted activities',normalization='Each row sums100percent before display rounding',
        cell_text='Rounded integer percent, <1 for positive entries below1percent, zeros blank',
        repetitions='Same1057 test recordings evaluated under three masks for loss conditions;3171 mask evaluations are not independent recordings',
        scope='One training seed and target; clean versus loss-augmented training; known exploratory test',
        font='Computer Modern Roman12pt',width_cm=16,format='PDF only'),indent=2)+'\n')


if __name__=='__main__':main()
