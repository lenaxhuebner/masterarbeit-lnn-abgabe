"""Consolidate saved NFS-Fi amplitude studies, paired errors, PDF figures and LaTeX."""
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR','/tmp/nfsfi-consolidated-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

import queue_nfsfi_parameter_matched_gru as main_paths
from plot_nfsfi_results import cm

ROOT=main_paths.ROOT
RESULTS=ROOT/'results/nfs_fi'
OUT=RESULTS/'amplitude_results_summary'
FIG=ROOT/'figures/nfs_fi/amplitude_results_summary'
TEX=RESULTS/'latex'
NAMES=['Push/Pull','Sweeping','Drawing Circle','Zig/Zag','Phone Typing',
       'Handshaking','Bending','Jumping','Rotating','Walking']
MODELS=['gru_no_time','gru98','cfc_real','cfc_constant']
LABELS=dict(gru_no_time='GRU64',gru98='GRU98',cfc_real='CfC echt',cfc_constant='CfC konstant')
SOURCES={}


def track(path):
    path=Path(path);SOURCES[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    path=Path(path);track(path);return json.loads(path.read_text())


def save(name,value):
    path=OUT/name;path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def write_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def stats(values):
    return dict(n=len(values),mean=float(np.mean(values)),
                sample_std=float(np.std(values,ddof=1)) if len(values)>1 else None)


def main_analysis():
    runs=[];classes=[];contrasts=[];matrices={m:[] for m in MODELS};supports={};target_ids={}
    for job in main_paths.JOBS:
        target=job['target'];seed=job['seed'];truth=None;ids=None;predictions={}
        for model in MODELS:
            path=main_paths.folder(job)/'gru98' if model=='gru98' else main_paths.reference(job,model)
            result=read(path/'results.json');cfg=read(path/'config.json');track(path/'test_predictions.npz')
            with np.load(path/'test_predictions.npz') as f:
                y=f['y_true'].copy();p=f['y_pred'].copy();sample_ids=f['sample_ids'].copy()
            if truth is None:truth=y;ids=sample_ids
            else:
                np.testing.assert_array_equal(truth,y);np.testing.assert_array_equal(ids,sample_ids)
            assert len(set(sample_ids))==len(sample_ids)
            if target not in target_ids:target_ids[target]=sample_ids.copy()
            else:np.testing.assert_array_equal(target_ids[target],sample_ids)
            assert cfg['feature_control']['mode']=='amplitude_difference' and cfg['readout']=='mean'
            assert result['completed_pt_epochs']==50 and result['completed_ft_epochs']==200
            acc=float(accuracy_score(y,p));macro=float(f1_score(y,p,labels=range(10),average='macro'))
            np.testing.assert_allclose([acc,macro],[result['test_accuracy'],result['test_macro_f1']],rtol=0,atol=1e-12)
            counts=confusion_matrix(y,p,labels=range(10));support=counts.sum(1)
            assert (support>0).all()
            if target not in supports:supports[target]=support.tolist()
            else:np.testing.assert_array_equal(support,supports[target])
            matrices[model].append(dict(target=target,seed=seed,counts=counts))
            precision,recall,f1,_=precision_recall_fscore_support(y,p,labels=range(10),zero_division=0)
            for i,name in enumerate(NAMES):
                classes.append(dict(target=target,seed=seed,model=model,class_index=i,activity=name,
                    precision=float(precision[i]),recall=float(recall[i]),f1=float(f1[i]),support=int(support[i])))
            runs.append(dict(target=target,seed=seed,model=model,accuracy=acc,macro_f1=macro,
                parameter_count=cfg['parameter_count'],test_samples=len(y),source=str(path.relative_to(ROOT))))
            predictions[model]=p
        for reference in ['gru_no_time','gru98','cfc_constant']:
            a=predictions['cfc_real']==truth;b=predictions[reference]==truth
            contrasts.append(dict(target=target,seed=seed,reference=reference,samples=len(truth),
                both_correct=int((a&b).sum()),cfc_only_correct=int((a&~b).sum()),
                reference_only_correct=int((~a&b).sum()),both_wrong=int((~a&~b).sum()),
                accuracy_difference=float(a.mean()-b.mean())))
    target_rows=[]
    for target in range(1,6):
        for model in MODELS:
            r=[v for v in runs if v['target']==target and v['model']==model]
            assert len(r)==3
            target_rows.append(dict(target=target,model=model,n_seeds=3,test_samples=r[0]['test_samples'],
                **{m:stats([v[m] for v in r]) for m in ['accuracy','macro_f1']}))
    overall={model:{metric:float(np.mean([r[metric]['mean'] for r in target_rows if r['model']==model]))
        for metric in ['accuracy','macro_f1']} for model in MODELS}
    class_rows=[]
    for i,name in enumerate(NAMES):
        row=dict(class_index=i,activity=name,unique_support=sum(s[i] for s in supports.values()),
                 min_target_support=min(s[i] for s in supports.values()))
        for model in MODELS:
            r=[v for v in classes if v['model']==model and v['class_index']==i]
            assert len(r)==15
            for metric in ['precision','recall','f1']:row[model+'_'+metric]=float(np.mean([v[metric] for v in r]))
        row['cfc_minus_gru98_f1']=row['cfc_real_f1']-row['gru98_f1']
        row['cfc_minus_gru64_f1']=row['cfc_real_f1']-row['gru_no_time_f1']
        class_rows.append(row)
    mean_matrices={}
    for model in MODELS:
        normalized=[]
        for r in matrices[model]:
            counts=r['counts'];normalized.append(counts/counts.sum(1,keepdims=True))
            write_csv(OUT/f'confusion_counts/{model}_target{r["target"]}_seed{r["seed"]}.csv',
                [dict(true_class=NAMES[i],**{NAMES[j]:int(counts[i,j]) for j in range(10)}) for i in range(10)])
        mean_matrices[model]=np.mean(normalized,axis=0)
        np.testing.assert_allclose(mean_matrices[model].sum(1),1,atol=1e-12)
        write_csv(OUT/f'confusion_percent/{model}.csv',
            [dict(true_class=NAMES[i],**{NAMES[j]:float(mean_matrices[model][i,j]*100) for j in range(10)}) for i in range(10)])
    # Every domain contributes a disjoint test set, repeated for each seed.
    assert sum(sum(s) for s in supports.values())==5222
    for a in range(1,6):
        for b in range(a+1,6):assert not set(target_ids[a])&set(target_ids[b])
    write_csv(OUT/'main_runs.csv',runs);write_csv(OUT/'per_class_runs.csv',classes)
    write_csv(OUT/'per_class_equal_target_mean.csv',class_rows);write_csv(OUT/'paired_errors.csv',contrasts)
    write_csv(OUT/'main_per_target.csv',[dict(target=r['target'],model=r['model'],n_seeds=3,test_samples=r['test_samples'],
        **{m+'_'+k:r[m][k] for m in ['accuracy','macro_f1'] for k in ['mean','sample_std']}) for r in target_rows])
    paired_targets=[]
    for target in range(1,6):
        values={r['model']:r for r in target_rows if r['target']==target}
        paired_targets.append(dict(target=target,**{ref+'_accuracy_difference':values['cfc_real']['accuracy']['mean']-values[ref]['accuracy']['mean']
            for ref in ['gru_no_time','gru98','cfc_constant']}))
    summary=dict(runs=runs,per_target=target_rows,equal_target_mean=overall,
        class_equal_target_mean=class_rows,paired_target_differences=paired_targets,
        unique_test_samples=5222,test_samples_by_target={t:sum(s) for t,s in supports.items()},
        class_support_by_target=supports,
        paired_seed_wins_against_gru98=sum(r['accuracy_difference']>0 for r in contrasts if r['reference']=='gru98'),
        note='Means first across three seeds per target, then across five targets with equal weight. Seeds reuse the same test recordings; folds share training data. No independence-based significance claim.')
    save('main_comparison.json',summary)
    return summary,mean_matrices


def overview(main):
    rows=[]
    def add(study,feature,model,target_count,n,acc,f1,source,sd=None,fsd=None,**extra):
        rows.append(dict(study=study,feature=feature,model=model,target_count=target_count,
            training_seeds=n,accuracy_mean=acc,accuracy_sd=sd,macro_f1_mean=f1,macro_f1_sd=fsd,
            source=source,**extra))
    for model,v in main['equal_target_mean'].items():
        add('main_five_targets','amplitude_difference',model,5,3,v['accuracy'],v['macro_f1'],
            'main_comparison.json',averaging='equal target mean; no SD attached to this pooled scope')
    amp=read(RESULTS/'amplitude_overnight/summary.json')
    for r in amp['per_target']:
        if r['study']=='raw_amplitude_control':
            add('amplitude_target1','amplitude',r['case'],1,3,r['test_accuracy']['mean'],r['test_macro_f1']['mean'],
                'amplitude_overnight/summary.json',r['test_accuracy']['sample_std'],r['test_macro_f1']['sample_std'],averaging='training seeds')
    for directory,study,feature in [
        ('normalization_confirmation_target1','sequence_zscore','amplitude_sequence_zscore'),
        ('amplitude_difference_confirmation_target1','differences_target1','amplitude_difference'),
        ('difference_time_scale_diagnosis','time_scaling','amplitude_difference'),
        ('cfc_gate_ablation_differences','gate_ablation','amplitude_difference'),
        ('liquid_amplitude_vs_difference','liquid_models','per_condition')]:
        s=read(RESULTS/directory/'summary.json')
        assert s['completed']==s['planned']
        for model,r in s['per_condition'].items():
            used_feature=('amplitude_difference' if model.endswith('_difference') else 'amplitude') if feature=='per_condition' else feature
            add(study,used_feature,model,1,r['n'],r['test_accuracy']['mean'],r['test_macro_f1']['mean'],
                directory+'/summary.json',r['test_accuracy']['sample_std'],r['test_macro_f1']['sample_std'],averaging='training seeds')
    signs=read(RESULTS/'sign_differences_target1_seed10/comparison.json')
    for model,r in signs['results'].items():
        add('sign_only_pilot','amplitude_difference_sign',model,1,1,r['test']['test_accuracy'],r['test']['test_macro_f1'],
            'sign_differences_target1_seed10/comparison.json',averaging='one training seed')
    aux=read(RESULTS/'amplitude_differences_target1_seed10/comparison.json')['results']['gru_with_time']['test']
    add('auxiliary_gru_time_input','amplitude_difference_dt','gru_with_time',1,1,aux['test_accuracy'],aux['test_macro_f1'],
        'amplitude_differences_target1_seed10/comparison.json',averaging='one training seed; changed input')
    loss=read(RESULTS/'packet_loss_amplitude_difference_target1/summary.json')
    assert loss['complete'] and loss['completed_metrics']==180
    for r in loss['groups']:
        add('inference_block_loss',r['feature'],r['case'],1,len(r['training_seeds']),
            r['accuracy']['mean'],r['macro_f1']['mean'],'packet_loss_amplitude_difference_target1/summary.json',
            r['accuracy']['seed_sample_std'],r['macro_f1']['seed_sample_std'],
            loss_rate=r['rate'],mask_repeats=1 if r['rate']==0 else 3,averaging='mask means within training seed, then seed mean/SD')
    write_csv(OUT/'experiment_overview.csv',rows);save('experiment_overview.json',rows)
    return rows


def figure_matrix(matrix,name,title,delta=False):
    fig,ax=plt.subplots(figsize=(16/2.54,18/2.54),layout='constrained')
    limit=float(np.abs(matrix).max()) if delta else 100
    image=ax.imshow(matrix,cmap='RdBu' if delta else 'Blues',vmin=-limit if delta else 0,vmax=limit,interpolation='nearest')
    ax.set_xticks(range(10),NAMES,rotation=55,ha='right',rotation_mode='anchor')
    ax.set_yticks(range(10),NAMES)
    ax.set(xlabel=cm('Vorhergesagte Aktivität'),ylabel=cm('Wahre Aktivität'),title=cm(title))
    for i in range(10):
        for j in range(10):
            v=matrix[i,j]
            if delta:
                if abs(v)<1:continue
                text=f'{v:+.1f}'
            else:
                if v<=0:continue
                text=r'$<1$' if v<1 else f'{v:.0f}'
            ax.text(j,i,text,ha='center',va='center',fontsize=12,
                    color='white' if abs(v)>.55*limit else 'black')
    fig.colorbar(image,ax=ax,fraction=.045,pad=.03,shrink=.7,
                 label='Differenz in Prozentpunkten' if delta else 'Anteil in %')
    fig.savefig(FIG/(name+'.pdf'));plt.close(fig)


def plots(main,matrices):
    plt.rcParams.update({'font.family':'serif','font.serif':['cmr10'],'mathtext.fontset':'cm',
        'font.size':12,'axes.labelsize':12,'axes.titlesize':12,'legend.fontsize':12,
        'xtick.labelsize':12,'ytick.labelsize':12,'axes.unicode_minus':False,
        'axes.formatter.use_mathtext':True,'pdf.fonttype':42})
    for model in MODELS:
        figure_matrix(matrices[model]*100,'confusion_'+model,
                      LABELS[model]+' | Amplitudendifferenzen\nMittel aus 5 Zielpersonen und 3 Seeds')
    figure_matrix((matrices['cfc_real']-matrices['gru98'])*100,'confusion_cfc_minus_gru98',
                  'CfC echt minus GRU98\nDifferenz der Zeilenanteile',delta=True)
    fig,ax=plt.subplots(figsize=(16/2.54,15/2.54),layout='constrained')
    for key,offset,color,label in [('cfc_minus_gru64_f1',-.17,'#2378a5','CfC minus GRU64'),
                                  ('cfc_minus_gru98_f1',.17,'#c9652a','CfC minus GRU98')]:
        values=[r[key]*100 for r in main['class_equal_target_mean']]
        ax.barh(np.arange(10)+offset,values,height=.3,label=label,color=color)
    ax.set_yticks(range(10),NAMES);ax.invert_yaxis();ax.axvline(0,color='grey',linewidth=.8)
    ax.set_xlabel('F1-Differenz in Prozentpunkten');ax.grid(axis='x',alpha=.2)
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.01),frameon=False)
    fig.savefig(FIG/'per_class_f1_gain.pdf');plt.close(fig)


def de(value):return f'{value:.2f}'.replace('.','{,}')


def pct(value):return de(value*100)+r'\,\%'


def pm(mean,sd):return de(mean*100)+r' \(\pm\) '+de(sd*100)


def latex(main,rows):
    TEX.mkdir(parents=True,exist_ok=True)
    top=main['equal_target_mean']
    person_lines=[]
    for target in range(1,6):
        table={r['model']:r for r in main['per_target'] if r['target']==target}
        person_lines.append(str(target)+' & '+' & '.join(pm(table[m]['accuracy']['mean'],table[m]['accuracy']['sample_std']) for m in MODELS)+r' \\')
    person_lines.append(r'\hline Mittel & '+' & '.join(de(top[m]['accuracy']*100) for m in MODELS)+r' \\')
    person_lines.append(r'Macro-F1 & '+' & '.join(de(top[m]['macro_f1']*100) for m in MODELS)+r' \\')
    def find(study,model):return next(r for r in rows if r['study']==study and r['model']==model)
    feature_lines=[]
    for label,study,model in [('GRU64','amplitude_target1','gru_no_time'),('CfC, echte Zeit','amplitude_target1','cfc_real'),('CfC, konstante Zeit','amplitude_target1','cfc_constant')]:
        raw=find(study,model);norm=find('sequence_zscore','gru' if model=='gru_no_time' else model)
        diff=find('differences_target1',model)
        feature_lines.append(label+' & '+' & '.join(pm(r['accuracy_mean'],r['accuracy_sd']) for r in [raw,norm,diff])+r' \\')
    ablation_labels={'cfc_full':r'Vollst\"andiger CfC','cfc_no_time':'Ohne Zeitterm',
        'cfc_no_time_matched':r'Ohne Zeitterm, Gr\"o\ss enausgleich','cfc_fixed_half':'Feste Mischung',
        'cfc_fixed_half_matched':r'Feste Mischung, Gr\"o\ss enausgleich','gru98':'GRU98, Lernratensuche'}
    ablation_lines=[]
    for model in ['cfc_full','cfc_no_time','cfc_no_time_matched','cfc_fixed_half','cfc_fixed_half_matched','gru98']:
        r=find('gate_ablation',model)
        ablation_lines.append(ablation_labels[model]+' & '+pm(r['accuracy_mean'],r['accuracy_sd'])+' & '+de(r['macro_f1_mean']*100)+r' \\')
    liquid_lines=[]
    for model,label in [('ncp_amplitude','CfC mit AutoNCP, Amplitude'),('ncp_difference','CfC mit AutoNCP, Differenz'),
                        ('ltc_amplitude','LTC, Amplitude'),('ltc_difference','LTC, Differenz')]:
        r=find('liquid_models',model)
        liquid_lines.append(label+' & '+pm(r['accuracy_mean'],r['accuracy_sd'])+' & '+de(r['macro_f1_mean']*100)+r' \\')
    loss_lines=[]
    for feature,label in [('amplitude','Amplitude'),('amplitude_difference','Differenz')]:
        for rate in [0,.3,.5,.7]:
            r=[next(v for v in rows if v['study']=='inference_block_loss' and v['feature']==feature and v['model']==model and v['loss_rate']==rate) for model in ['gru_no_time','cfc_real','cfc_constant']]
            loss_lines.append(label+' & '+str(int(rate*100))+' & '+' & '.join(de(v['accuracy_mean']*100) for v in r)+r' \\')
    gains=sorted(main['class_equal_target_mean'],key=lambda r:r['cfc_minus_gru98_f1'],reverse=True)
    gain_text=', '.join(r['activity']+' (+'+de(r['cfc_minus_gru98_f1']*100)+' Prozentpunkte)' for r in gains[:3])
    body=r'''% Einbindung in eine bestehende Arbeit; Tabellen nutzen nur Standard-LaTeX.
% Abbildungen: siehe separat bereitgestellte nfsfi_error_figures.tex (graphicx erforderlich).
\section{NFS-Fi: Amplitudendarstellung und Vergleich rekurrenter Modelle}
\label{sec:nfsfi_amplitude_results}

\paragraph{Versuchsrahmen.}
Die folgenden eigenen Experimente verwenden die f\"unf ausgewerteten
Zieldom\"anen der \"offentlichen NFS-Fi-Demo, im Folgenden als Zielpersonen
bezeichnet. Es handelt sich nicht um eine Reproduktion der Hauptkennzahl des
WiAnchor-Papers. Die ver\"offentlichten Amplituden sind bereits vorverarbeitet
und dom\"anenweise skaliert; sie entsprechen der Amplitude eines konjugierten
Produkts zweier CSI-Streams. Die bestehende Skalierung vor der Datenaufteilung
bleibt eine Einschr\"ankung.

Im Hauptvergleich erhielten die Modelle 117 benachbarte Amplitudendifferenzen
und einen konstanten Nullkanal. Der erste Differenzvektor war null; es erfolgte
keine Division durch den Zeitabstand. RSSI, Phase und das urspr\"ungliche
Zeit-Embedding wurden ausgeschlossen. Der gemeinsame Eingabe-MLP blieb
erhalten. Der Mittelwert der g\"ultigen rekurrenten Ausgaben diente als
Sequenzrepr\"asentation; Padding ging nicht in diesen Mittelwert ein.

Je Zielperson wurden die Seeds 10, 11 und 12 mit identischer Aufteilung
verwendet. Jeder Lauf umfasste 50 Epochen Quellvortraining und 200 Epochen
Anpassung an die Zielperson, einschlie\ss lich Quell-Replay. Der
Vortrainingscheckpoint wurde anhand des Quellvalidierungsverlusts und der
Anpassungscheckpoint anhand des Zielvalidierungsverlusts ausgew\"ahlt.
Im Gegensatz zum urspr\"unglichen Demo-Protokoll wurde nicht beim Erreichen
einer Test-Accuracy von 90\,\% abgebrochen. Die Tests wurden allerdings bereits
in vorausgehenden explorativen Untersuchungen betrachtet und sind deshalb
keine neue unabh\"angige Best\"atigung.

\paragraph{Hauptvergleich und Kontrolle der Modellgr\"o\ss e.}
Die urspr\"ungliche GRU64 hatte 51.914 Parameter, der dichte CfC 76.490.
Zus\"atzlich wurde eine GRU mit 98 Hidden Units und 76.258 Parametern
trainiert. Die Abweichung zum CfC betr\"agt damit etwa 0,30\,\%.
Hierzu wurden nur der rekurrente Zustand und die erste nachfolgende
Projektion verbreitert. Die bisherigen modellspezifischen Lernraten und
Regularisierungen blieben bestehen; dieser Versuch kontrolliert die
Parameterzahl, jedoch nicht alle Optimierungseinfl\"usse.

\begin{table}[htbp]
\centering
\caption{Test-Accuracy mit Amplitudendifferenzen in Prozent.
Je Person: Mittelwert und Stichprobenstandardabweichung \"uber drei Seeds.
Die letzten beiden Zeilen gewichten alle f\"unf Zielpersonen gleich.}
\label{tab:nfsfi_main_differences}
\begin{tabular}{lrrrr}
\hline
Zielperson & GRU64 & GRU98 & CfC echt & CfC konstant \\
\hline
'''+'\n'.join(person_lines)+r'''
\hline
\end{tabular}
\end{table}

Der CfC mit echten Paketabst\"anden lag im Personenmittel um
'''+de((top['cfc_real']['accuracy']-top['gru_no_time']['accuracy'])*100)+r''' Prozentpunkte vor der GRU64 und um
'''+de((top['cfc_real']['accuracy']-top['gru98']['accuracy'])*100)+r''' Prozentpunkte vor der GRU98.
Der mittlere Vorsprung bestand bei jeder der f\"unf Zielpersonen; in
14 der 15 gepaarten Person-Seed-Vergleiche lag die Accuracy \"uber der GRU98.
Diese Wiederholungen sind nicht als 15 unabh\"angige Personen zu behandeln:
Die Seeds verwenden dieselben Testaufnahmen, und die Quelltrainingsmengen
der Folds \"uberlappen. Es wird daher keine statistisch signifikante oder
allgemeing\"ultige \"Uberlegenheit behauptet.

\paragraph{Nutzen der Zeitinformation.}
Der CfC mit konstantem Paketabstand wurde separat trainiert. Der feste
Abstand wurde ausschlie\ss lich aus positiven Quelltrainingsabst\"anden
bestimmt; erster Abstand und Padding blieben null. Paketanzahl, Reihenfolge
und Amplitudenwerte blieben identisch. Gegen\"uber dieser Kontrolle betrug
der Accuracy-Vorteil der echten Zeit im Personenmittel nur
'''+de((top['cfc_real']['accuracy']-top['cfc_constant']['accuracy'])*100)+r''' Prozentpunkte. Der CfC-Vorsprung gegen\"uber der GRU
l\"asst sich damit kaum auf die gemessenen unregelm\"a\ss igen Abst\"ande
zur\"uckf\"uhren. Konstante Abst\"ande entfernen nicht die zeitliche
Reihenfolge oder die rekurrente Verarbeitung.

\paragraph{Klassenweise Fehleranalyse.}
Die Auswertung der gespeicherten Vorhersagen reproduzierte die bisherigen
Accuracy- und Macro-F1-Werte. Precision, Recall und F1 wurden zun\"achst je
Person und Seed berechnet und anschlie\ss end gleichgewichtet gemittelt.
Gegen\"uber GRU98 lagen die gr\"o\ss ten F1-Gewinne bei
'''+gain_text+r'''. Phone Typing unterschied sich dagegen nur
um etwa 0,05 Prozentpunkte. Der Vorteil ist somit nicht gleichm\"a\ss ig
auf alle Aktivit\"aten verteilt. Ein bestimmter gelernter interner
Mechanismus l\"asst sich aus diesen Fehlerh\"aufigkeiten nicht ablesen.
Bei Zielperson 4 enthielt beispielsweise Drawing Circle nur drei
Testaufnahmen, weshalb einzelne Fehler klassenweise stark ins Gewicht fallen.
Die beigef\"ugten Konfusionsmatrizen mitteln Zeilenanteile je Person und
Seed; sie sind keine Matrix aus zus\"atzlichen unabh\"angigen Aufnahmen.

\paragraph{Amplitudenniveau und Normalisierung.}
F\"ur Zielperson 1 wurden 117 ver\"offentlichte Amplitudenkan\"ale ohne
zus\"atzlichen Z-Score, mit aufnahmeweiser kanalbezogener Standardisierung
sowie als Differenzen verglichen. Die Standardisierung setzte Mittelwert
und Populationsstandardabweichung je Aufnahme und Kanal auf null bzw. eins;
sie verwendete keine Aktivit\"atslabels und schloss Padding aus.

\begin{table}[htbp]
\centering
\caption{Test-Accuracy in Prozent bei Zielperson 1 \"uber drei Seeds.
Ohne Z-Score bleibt die urspr\"ungliche ver\"offentlichte Skalierung erhalten.
Differenzen haben den bisherigen zus\"atzlichen Nullkanal (118 statt 117 Eingaben).}
\label{tab:nfsfi_feature_controls}
\begin{tabular}{lrrr}
\hline
Modell & Ohne Z-Score & Mit Z-Score & Differenzen \\
\hline
'''+'\n'.join(feature_lines)+r'''
\hline
\end{tabular}
\end{table}

Unter den beibehaltenen Trainingseinstellungen verschlechterte die
Standardisierung die Accuracy um ungef\"ahr 21 bis 23 Prozentpunkte.
Dies deutet auf hilfreiche Informationen in Amplitudenniveau und
Schwankungsst\"arke hin, isoliert jedoch deren Bedeutung nicht von
Optimierungseffekten. Solche Merkmale k\"onnen neben Aktivit\"aten auch
Aufnahmebedingungen und Dom\"anenunterschiede enthalten. Die echte Zeit
konnte den Informationsverlust nicht kompensieren. Auf dieser einzelnen
Zielperson brachte der dichte CfC mit unver\"anderten Amplituden keinen
Vorteil gegen\"uber der GRU64; der Modellvergleich h\"angt damit auch
von der Eingabedarstellung ab.

\paragraph{Zeitskalierung.}
Eine weitere Diagnose teilte die echten Abst\"ande durch deren Mittelwert
im Quelltraining und verglich sie mit konstantem Abstand eins. Beide
Bedingungen erhielten dieselbe Suche mit drei Lernratenfaktoren
'''+r'((0{,}3), (1), (3))'+r'''. Diese Faktoren skalierten die bisherigen
Vortrainings- und Anpassungslernraten gemeinsam. Die Auswahl erfolgte mit
Seed 10 ausschlie\ss lich nach Zielvalidierungsverlust, nachdem der
Vortrainingscheckpoint per Quellvalidierung bestimmt worden war.
Alle Entscheidungen wurden vor neuer Testauswertung festgehalten;
Seeds 11 und 12 erhielten die gew\"ahlten Einstellungen ohne neue Suche.
Skalierte echte Zeit erreichte '''+pct(find('time_scaling','real_scaled')['accuracy_mean'])+r''', die
Konstant-eins-Kontrolle '''+pct(find('time_scaling','constant_one')['accuracy_mean'])+r'''.
Die Skalierung verbesserte die bisherige Accuracy des CfC mit echten
Sekundenabst\"anden von '''+pct(find('differences_target1','cfc_real')['accuracy_mean'])+r''' nicht.

\paragraph{Komponenten der CfC-Zustandsberechnung.}
Der vollst\"andige CfC mischt zwei nichtlineare Zustandskandidaten \"uber
\(g_t=\sigma(a_t\Delta t+b_t)\).
Eine Kontrolle entfernte den expliziten Zeitterm und damit den zugeh\"origen
Parameterkopf, sodass \(g_t=\sigma(b_t)\) galt. Eine weitere Kontrolle
entfernte beide Gate-K\"opfe und setzte \(g_t=0{,}5\).
Neben Kontrollen mit unver\"anderter Backbonebreite 128 wurden Varianten
mit den Breiten 154 bzw. 192 und ann\"ahernd gleicher Gesamtparameterzahl
untersucht. Inaktive Gewichte wurden nicht als Modellkapazit\"at gez\"ahlt.
Auch GRU98 erhielt hier dieselbe Anzahl Lernratenkandidaten und Epochen;
modellspezifische Ausgangslernraten und Regularisierung blieben erhalten.

\begin{table}[htbp]
\centering
\caption{Komponentenuntersuchung bei Zielperson 1 mit Amplitudendifferenzen.
Accuracy: Mittelwert und SD in Prozent; Macro-F1: Mittelwert in Prozent,
jeweils drei Seeds nach Validierungsauswahl.}
\label{tab:nfsfi_gate_controls}
\begin{tabular}{lrr}
\hline
Variante & Accuracy & Macro-F1 \\
\hline
'''+'\n'.join(ablation_lines)+r'''
\hline
\end{tabular}
\end{table}

Bei angeglichener Parameterzahl blieb ohne expliziten Zeitterm ein gro\ss er
Teil der Leistung erhalten. Die feste Mischung schnitt schw\"acher ab,
lag aber ebenfalls vor der abgestimmten GRU98. Dies liefert Hinweise auf
die Bedeutung der adaptiven Mischung und weiterer Architekturmerkmale,
jedoch keinen isolierten Nachweis eines Vorteils durch Kontinuit\"at.
Die Verbreiterung des Backbones ist selbst eine Architektur\"anderung.
Die Kontrolle auf konstanter Zeit und die Entfernung des Zeitterms sind
au\ss erdem unterschiedliche Parametrisierungen und keine identischen Modelle.

\paragraph{AutoNCP und LTC.}
CfC mit AutoNCP und LTC wurden f\"ur beide Eingabedarstellungen bei
Zielperson 1 mit derselben Anzahl Lernratenkandidaten und Epochen untersucht.
AutoNCP hatte 128 Zustandsneuronen mit 64 Motor-Ausgabemerkmalen und
festgehaltener Verdrahtung. LTC verwendete 64 Zust\"ande und sechs numerische
ODE-Unterschritte. Eingabe-MLP, Mean-Pooling und Klassifikationskopf
entsprachen dem gemeinsamen Rahmen. Feste Masken und maskierte
Gewichtskoeffizienten wurden separat dokumentiert; es handelt sich nicht
um einen exakt parameterbudgetgleichen Vergleich.

\begin{table}[htbp]
\centering
\caption{Weitere Liquid-Varianten bei Zielperson 1, jeweils drei Seeds.
Accuracy als Mittelwert und SD in Prozent, Macro-F1 als Mittelwert in Prozent.}
\label{tab:nfsfi_liquid_controls}
\begin{tabular}{lrr}
\hline
Variante & Accuracy & Macro-F1 \\
\hline
'''+'\n'.join(liquid_lines)+r'''
\hline
\end{tabular}
\end{table}

LTC mit Amplitude war stark seedabh\"angig: Die Accuracies betrugen
91{,}86\,\%, 27{,}44\,\% und 92{,}24\,\%. Der schwache Lauf wurde
nicht aus dem Mittelwert entfernt. AutoNCP und LTC verbesserten die
Differenzmethode gegen\"uber dem dichten CfC nicht. Der gute
AutoNCP-Amplitudenwert auf einer Zielperson ist wegen abweichender
Parameterzahlen und des zus\"atzlichen Suchbudgets kein gesicherter
allgemeiner Modellvorteil gegen\"uber den fr\"uheren GRU-Referenzen.

\paragraph{Zus\"atzlicher blockweiser Paketverlust.}
Die sauber trainierten Modelle f\"ur Zielperson 1 wurden ohne erneutes
Training unter zus\"atzlichem Blockverlust ausgewertet. Alle Modelle,
Darstellungen und Trainings-Seeds erhielten dieselben Masken; je positiver
Verluststufe gab es drei Masken. Anfang und Ende blieben erhalten.
Amplitudendifferenzen wurden erst nach der Paketentfernung berechnet,
echte Abst\"ande \"uber L\"ucken aufsummiert. Es erfolgte keine Interpolation.

\begin{table}[htbp]
\centering
\caption{Test-Accuracy bei zus\"atzlichem Blockverlust, Zielperson 1.
Mittel zuerst \"uber Masken, dann \"uber drei Trainings-Seeds; Werte in Prozent.}
\label{tab:nfsfi_block_loss_amplitude}
\begin{tabular}{llrrr}
\hline
Eingabe & Verlust in \% & GRU64 & CfC echt & CfC konstant \\
\hline
'''+'\n'.join(loss_lines)+r'''
\hline
\end{tabular}
\end{table}

Der CfC zeigte bei Differenzen einen gr\"o\ss eren Vorsprung gegen\"uber
der GRU, aber keinen wachsenden Zusatznutzen echter Abst\"ande.
Die Ergebnisse messen Robustheit gegen Testst\"orungen, nicht den Effekt
eines Trainings mit Verlustaugmentation und keine urspr\"ungliche
Funkverlustquote. Maskenwiederholungen sind keine unabh\"angigen Testaufnahmen.

\paragraph{Weitere explorative Kontrollen.}
Die Reduktion auf das Vorzeichen der Amplituden\"anderung erreichte mit
echter Zeit 76{,}54\,\% und mit konstanter Zeit 79{,}47\,\% Accuracy
(Zielperson 1, nur Seed 10) und wurde nicht weiterverfolgt.
Eine GRU mit zus\"atzlichem Zeitabstand im Eingang erreichte im selben
Einzel-Seed-Piloten 91{,}11\,\% statt 87{,}89\,\% ohne diesen Eingang.
Diese ver\"anderte GRU-Eingabe ist eine Hilfskontrolle und kein \"uber
mehrere Seeds best\"atigtes Hauptergebnis.

\paragraph{Einordnung.}
Der Hauptvergleich zeigt einen CfC-Vorsprung mit Amplitudendifferenzen,
der auch bei ann\"ahernd gleicher Parameterzahl bestehen bleibt.
Ein stabiler zus\"atzlicher Nutzen der gemessenen Abst\"ande wurde nicht
nachgewiesen. Die Komponentenuntersuchung st\"utzt eine Beteiligung der
adaptiven Mischung, isoliert aber keinen einzigen kausalen Mechanismus.
Es wird keine allgemeine \"Uberlegenheit kontinuierlicher Modelle
behauptet. Eine verbliebene offene Frage ist, ob der Vorsprung \"uber
alle f\"unf Zielpersonen nach gleich gro\ss er Lernratensuche f\"ur
GRU98 und CfC bestehen bleibt; bisher fand diese abgestimmte Kontrolle
nur bei Zielperson 1 statt. Weitere Trainings sind nur dann erforderlich,
wenn die Arbeit diese st\"arkere Architekturaussage beanspruchen soll.
'''
    (TEX/'nfsfi_experiments.tex').write_text(body)
    (TEX/'nfsfi_error_figures.tex').write_text(r'''% Benötigt graphicx. Pfade relativ zum Projektwurzelverzeichnis.
\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{figures/nfs_fi/amplitude_results_summary/per_class_f1_gain.pdf}
\caption{Klassenweiser F1-Vorsprung des CfC mit echten Abst\"anden gegen\"uber
GRU64 und GRU98 bei Amplitudendifferenzen. Gleichgewichtetes Mittel \"uber
f\"unf Zielpersonen und drei Seeds. Unterschiedlicher Klassen-Support und
kleine Klassen bei Zielperson 4 begrenzen die Interpretation.}
\label{fig:nfsfi_class_f1_gain}
\end{figure}

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{figures/nfs_fi/amplitude_results_summary/confusion_cfc_minus_gru98.pdf}
\caption{Differenz der zeilenweise normalisierten Konfusionsmatrizen:
CfC mit echten Abst\"anden minus GRU98. Positiver Diagonalwert bedeutet
h\"oheren Recall, positiver Wert au\ss erhalb der Diagonale mehr
Verwechslungen dieser Klassen. Mittel aus f\"unf Zielpersonen und drei Seeds.}
\label{fig:nfsfi_confusion_difference}
\end{figure}
''')
    (TEX/'nfsfi_report.tex').write_text(r'''\documentclass[12pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[ngerman]{babel}
\usepackage[textwidth=16cm,margin=2.5cm]{geometry}
\usepackage{graphicx}
\begin{document}
\input{results/nfs_fi/latex/nfsfi_experiments.tex}
\input{results/nfs_fi/latex/nfsfi_error_figures.tex}
\end{document}
''')


def reports(main,rows):
    top=main['equal_target_mean'];gains=sorted(main['class_equal_target_mean'],key=lambda r:r['cfc_minus_gru98_f1'],reverse=True)
    text='''# NFS-Fi: konsolidierte Amplitudenexperimente

Keine neuen Trainingsläufe. Alle Hauptkennzahlen wurden aus den gespeicherten Testvorhersagen reproduziert. Analyse umfasst den Amplituden-/Differenzvergleich und seine Kontrollen; frühere370-Merkmals-Screenings und der ursprüngliche testgesteuerte Demo-Lauf bleiben getrennte historische Vorversuche.

## Hauptvergleich

Fünf Zielpersonen, je drei Seeds, Amplitudendifferenzen, Mean-Pooling,50 PT-/200 FT-Epochen, validierungsbasierte Checkpointwahl. Bestehende modellspezifische Trainingsparameter, keine neue Lernratenauswahl in allen fünf Folds.

| Modell | Parameter | Accuracy | Macro-F1 |
|---|---:|---:|---:|
'''
    counts=dict(gru_no_time=51914,gru98=76258,cfc_real=76490,cfc_constant=76490)
    for m in MODELS:text+=f"| {LABELS[m]} | {counts[m]} | {100*top[m]['accuracy']:.2f} % | {100*top[m]['macro_f1']:.2f} % |\n"
    text+='''
Zuerst Mittel über Seeds je Zielperson, dann gleiche Gewichtung aller fünf Personen.5222 unterschiedliche Testaufnahmen über die fünf Zieldomänen; jede Aufnahme wird je Modell unter drei Seeds vorhergesagt. Kein unabhängiges n=15 für Personen. Überlappende Quelltrainingsmengen und bekannte explorative Tests begrenzen Signifikanz-/Generalisierungsaussagen.

Der CfC liegt in allen fünf Personenmitteln über GRU98 und in14/15 gepaarten Seed-Vergleichen. Keine Behauptung statistischer Signifikanz. Die größere GRU kontrolliert Parameterzahl, nicht alle Optimierungseinflüsse.

## Klassenweise Erkenntnisse

Die größten F1-Gewinne des CfC gegenüber GRU98 (gleiche Gewichtung von Personen/Seeds):

'''
    for r in gains[:3]:text+=f"- {r['activity']}: +{100*r['cfc_minus_gru98_f1']:.2f} Prozentpunkte.\n"
    text+='''
Phone Typing ist mit ca.+0,05 Prozentpunkten praktisch gleichauf. Klassenweise Unterschiede zeigen, wo der Vorteil entsteht, nicht welchen internen Mechanismus ein Netz gelernt hat. Zielperson4 hat bei Drawing Circle nur drei Testbeispiele; Klassenmetriken können dort stark schwanken.

## Kernaussagen und Grenzen

- Der CfC-Vorsprung besteht im untersuchten Differenzprotokoll trotz annähernd gleicher Parameterzahl.
- Konstante Zeitabstände erreichen fast dieselben Ergebnisse. Exakte Zeiten erklären den größten Teil des Modellvorsprungs nicht.
- Normale117er-Amplituden und aufnahmeweiser Z-Score wurden bisher nur für Zielperson1 über drei Seeds verglichen. Dort sind GRU/CfC ohne zusätzlichen Z-Score ähnlich stark, mit Z-Score deutlich schwächer. Kein pauschales Modellranking über alle Eingaben.
- Die Komponentenuntersuchung mit gleicher Zahl von LR-Kandidaten gilt nur für Zielperson1. Adaptive Mischung scheint hilfreich; Größenausgleich verändert zusätzlich den Backbone. Kein isolierter Nachweis von Kontinuität.
- AutoNCP/LTC haben andere Parameterzahlen. LTC auf normalen Amplituden ist instabil; der schwache Seed bleibt im Mittelwert.
- Paketverlust nach sauberem Training ist eine Inferenz-Robustheitsanalyse, keine Verlustaugmentation. Masken zuerst innerhalb Seed mitteln; nicht als unabhängige Trainingsläufe zählen.
- Vorzeichen- und GRU-Zeiteingabe-Piloten haben nur einen Seed und werden getrennt ausgewiesen.
- Keine weiteren Varianten erforderlich, um diese begrenzten Aussagen zu berichten. Für einen stärkeren Architekturvergleich wäre dieselbe LR-Suche für GRU98 und CfC in den übrigen vier Personen der relevante offene Kontrollversuch. Er wurde hier nicht gestartet.

## Dateien

- experiment_overview.csv/json: kompakte Übersicht aller hier zusammengeführten Versuchsgruppen, mit Scope und Streuungsdefinition.
- main_per_target.csv und main_runs.csv: Hauptvergleich je Person und Seed.
- per_class_runs.csv und per_class_equal_target_mean.csv: Precision/Recall/F1 und Support.
- paired_errors.csv: gepaarte richtige/falsche Vorhersagen auf identischen Aufnahmen; keine Signifikanztests.
- confusion_counts/: Zählmatrizen je Person/Seed. confusion_percent/: mittlere zeilennormierte Anteile, gleiche Personengewichte.
- main_comparison.json: zusammengefasste Hauptanalyse und Support je Person/Klasse.
- provenance.json: Quellenhashes und Prüfungen.
- ../latex/nfsfi_experiments.tex: einbindbarer Ergebnistext.
- ../latex/nfsfi_error_figures.tex: optionale Abbildungseinbindung.
- ../latex/nfsfi_report.tex: eigenständiger LaTeX-Rahmen, aus Projektwurzel kompilieren.

PDF-Abbildungen: figures/nfs_fi/amplitude_results_summary. Computer Modern Roman12pt,16cm Breite, keine PNG-Dateien. Confusion-Matrizen sind Mittel von Zeilenanteilen über Personen und Seeds und dürfen nicht als neue unabhängige Aufnahmen interpretiert werden. Positiver Wert in einer Differenzmatrix bedeutet außerhalb der Diagonale mehr Fehlzuordnungen, auf der Diagonale höheren Recall.

Reproduktion: data/processed/wimans/env/bin/python scripts/summarize_nfsfi_amplitude_results.py
'''
    (OUT/'README.md').write_text(text)
    (FIG/'README.md').write_text('''# NFS-Fi: Fehleranalyse des Hauptvergleichs

- [Klassenweiser F1-Vorsprung](per_class_f1_gain.pdf)
- [GRU64](confusion_gru_no_time.pdf)
- [GRU98](confusion_gru98.pdf)
- [CfC mit echter Zeit](confusion_cfc_real.pdf)
- [CfC mit konstanter Zeit](confusion_cfc_constant.pdf)
- [Differenz CfC echt minus GRU98](confusion_cfc_minus_gru98.pdf)

Amplitudendifferenzen, fünf Zielpersonen, drei Seeds. Zeilennormierung zuerst innerhalb Person/Seed, anschließend gleiche Gewichtung. Keine Zusammenfassung zu künstlich unabhängigen zusätzlichen Aufnahmen. Zeilen wahr, Spalten vorhergesagt. Positive Off-Diagonalwerte in der Differenzmatrix sind mehr Verwechslungen. Der klassenweise F1 wird separat je Person/Seed berechnet, nicht aus der gemittelten Matrix.

[Ergebnisbericht](../../../results/nfs_fi/amplitude_results_summary/README.md), [CSV-Übersicht](../../../results/nfs_fi/amplitude_results_summary/experiment_overview.csv), [LaTeX](../../../results/nfs_fi/latex/nfsfi_experiments.tex).
''')


def main():
    for p in [OUT,FIG,TEX]:p.mkdir(parents=True,exist_ok=True)
    main,matrices=main_analysis();rows=overview(main)
    plots(main,matrices);latex(main,rows);reports(main,rows)
    track(Path(__file__).resolve())
    save('provenance.json',dict(source_sha256=SOURCES,
        checks='All60 main model/target/seed predictions reproduce saved accuracy and macroF1, matching labels/IDs/support; normalized matrix rows sum1; completed study counts verified.',
        main_scope='5 targets x3 training seeds x4 models, same splits and mean readout, amplitude differences',
        uncertainty='Seed SD per target; equal target means. No independence-based significance tests or inference of causality.',
        output='PDF only, Computer Modern Roman12pt,16cm width; existing experiments unchanged; no new training'))
    print(json.dumps(dict(completed=True,overview_rows=len(rows),main_runs=len(main['runs']),
        top_class_gains=[dict(activity=r['activity'],f1_gain_pp=r['cfc_minus_gru98_f1']*100)
            for r in sorted(main['class_equal_target_mean'],key=lambda r:r['cfc_minus_gru98_f1'],reverse=True)[:3]])),flush=True)


if __name__=='__main__':main()
