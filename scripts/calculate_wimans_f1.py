"""Compute F1 from existing WiMANS predictions, without inference or argmax conversion."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/wimans/f1_scores'
ACTIVITIES=['Ruhe','Gehen','Drehen','Springen','Winken','Hinlegen','Aufheben','Hinsetzen','Aufstehen']


def save(name,value):
    path=OUT/name
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def csv_save(name,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def scores(y,p,multilabel):
    if multilabel:
        y=np.asarray(y,dtype=bool).reshape(-1,9)
        p=np.asarray(p,dtype=bool).reshape(-1,9)
        assert y.shape==p.shape and np.all(y.sum(1)<=1)
        active=y.any(1)
        result=dict(overall_accuracy=float((y==p).all(1).mean()),
            macro_f1=float(f1_score(y,p,average='macro',zero_division=0)),
            micro_f1=float(f1_score(y,p,average='micro',zero_division=0)),
            weighted_f1=float(f1_score(y,p,average='weighted',zero_division=0)),
            present_macro_f1=float(f1_score(y[active],p[active],average='macro',zero_division=0)),
            presence_f1=float(f1_score(active,p.any(1),zero_division=0)),positions=len(y))
        # Independent TP/FP/FN calculation verifies exact multilabel semantics.
        tp=(y&p).sum(0);fp=(~y&p).sum(0);fn=(y&~p).sum(0)
        den=2*tp+fp+fn
        manual=np.divide(2*tp,den,out=np.zeros(9,dtype=float),where=den>0)
        np.testing.assert_allclose(manual.mean(),result['macro_f1'])
        pr,re,f1,support=precision_recall_fscore_support(y,p,average=None,zero_division=0)
    else:
        y=np.asarray(y);p=np.asarray(p)
        assert y.shape==p.shape and y.ndim==1
        result=dict(overall_accuracy=float((y==p).mean()),positions=len(y),**{
            average+'_f1':float(f1_score(y,p,labels=np.arange(9),average=average,zero_division=0))
            for average in ['macro','micro','weighted']})
        np.testing.assert_allclose(result['micro_f1'],result['overall_accuracy'])
        pr,re,f1,support=precision_recall_fscore_support(y,p,labels=np.arange(9),average=None,zero_division=0)
    per_class=[dict(class_index=i,activity=ACTIVITIES[i],precision=float(pr[i]),recall=float(re[i]),
                    f1=float(f1[i]),support=int(support[i])) for i in range(9)]
    return result,per_class


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[];classes=[];sources={}
    def register(path):sources[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    for model in ['pooled_lstm','native_lstm','native_cfc_partial']:
        path=ROOT/'results/wimans/confusion_matrices'/model/'predictions.npz';register(path)
        existing=json.loads((path.parent/'metrics.json').read_text())['seeds']
        with np.load(path) as f:
            for seed,p in zip(f['seeds'],f['predicted']):
                metrics,perclass=scores(f['targets'],p,True)
                old=next(r for r in existing if r['seed']==int(seed))
                np.testing.assert_allclose(metrics['overall_accuracy'],old['overall_accuracy'])
                meta=dict(study='multi_person',model=model,training_seed=int(seed),loss_model='clean',loss_rate=0.,mask_seed=0)
                rows.append(dict(**meta,**metrics));classes.extend(dict(**meta,**r) for r in perclass)
    for path in sorted((ROOT/'results/wimans/single_person_lstm').glob('seed_*/best_predictions.npz')):
        register(path)
        with np.load(path) as f:metrics,perclass=scores(f['target'],f['predicted'],False)
        meta=dict(study='single_person',model='single_person_lstm',training_seed=int(path.parent.name.split('_')[1]),
                  loss_model='clean',loss_rate=0.,mask_seed=0)
        rows.append(dict(**meta,**metrics));classes.extend(dict(**meta,**r) for r in perclass)
    for model in ['native_lstm','native_cfc_partial']:
        for path in sorted((ROOT/'results/wimans/packet_loss'/model).glob('*.npz')):
            register(path)
            old=json.loads(path.with_name(path.stem+'_metrics.json').read_text())
            with np.load(path) as f:metrics,perclass=scores(f['targets'],f['predicted'],True)
            np.testing.assert_allclose(metrics['present_macro_f1'],old['present_macro_f1'])
            np.testing.assert_allclose(metrics['overall_accuracy'],old['overall_accuracy'])
            meta=dict(study='packet_loss',model=model,training_seed=old['training_seed'],
                loss_model=old['loss_model'],loss_rate=old['loss_rate'],mask_seed=old['mask_seed'])
            rows.append(dict(**meta,**metrics));classes.extend(dict(**meta,**r) for r in perclass)
    groups=[]
    keys=sorted({(r['study'],r['model'],r['loss_model'],r['loss_rate']) for r in rows})
    for study,model,pattern,rate in keys:
        values=[r for r in rows if (r['study'],r['model'],r['loss_model'],r['loss_rate'])==(study,model,pattern,rate)]
        group=dict(study=study,model=model,loss_model=pattern,loss_rate=rate,n=len(values),
            averaging='loss masks, one training seed39' if study=='packet_loss' else 'training seeds')
        for metric in ['overall_accuracy','macro_f1','micro_f1','weighted_f1','present_macro_f1','presence_f1']:
            if metric not in values[0]:continue
            data=[r[metric] for r in values]
            group[metric+'_mean']=float(np.mean(data))
            group[metric+'_sample_std']=float(np.std(data,ddof=1)) if len(data)>1 else None
        groups.append(group)
    csv_save('per_run.csv',rows);csv_save('per_class.csv',classes);csv_save('summary.csv',groups)
    save('summary.json',dict(groups=groups,per_run=rows,
        definition='Macro/micro/weighted F1 over the original9 activity outputs, all fixed person positions; no argmax, no absence pseudo-class. False-positive activities at absent positions count.',
        present_macro_f1='Separate metric restricted to truly present persons; ignores false positives at absent positions.',
        single_person='Separate9-class argmax task; not directly comparable to multi-person outputs.',
        uncertainty='Sample SD across training seeds, or across loss masks for packet_loss. Repeated masks/seeds share the test set.',
        limitations='Original test-selected checkpoints; incomplete CfC seed39 only; exploratory, no retraining or inference.'))
    save('provenance.json',dict(source_sha256=sources,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        checks='Manual TP/FP/FN agrees with sklearn; stored accuracies and existing present-F1 reproduce; single-label microF1 equals accuracy'))
    (OUT/'README.md').write_text('''# WiMANS: ergänzte F1-Scores

Berechnung ausschließlich aus gespeicherten Vorhersagen, kein erneutes Training und keine neue GPU-Auswertung.

`summary.csv` / `summary.json`: Mittelwerte und Stichprobenstandardabweichungen. `per_run.csv`: einzelne Seeds bzw. Verlustmasken. `per_class.csv`: Precision, Recall, F1 und Support je Aktivität. `provenance.json`: Quellenhashes und numerische Prüfungen. Alle Werte in den Dateien liegen zwischen 0 und 1.

Macro-F1 gewichtet die neun ursprünglichen Aktivitäten gleich; Micro-F1 summiert deren TP/FP/FN vor der Berechnung. Beim Multi-Person-Versuch werden alle festen Personenpositionen einzeln berücksichtigt. Mehrfachvorhersagen bleiben erhalten (ursprüngliche Sigmoid-Schwelle), keine Umwandlung in Argmax. Abwesenheit entspricht neun negativen Zielen und wird nicht als zehnte Aktivität ergänzt. Falsch vorhergesagte Aktivitäten bei Abwesenheit zählen als False Positives. Korrekte Abwesenheit steigert den Aktivitäts-F1 nicht durch True Negatives. `present_macro_f1` ist zusätzlich nur auf echte Anwesende eingeschränkt und daher eine andere Kennzahl.

Die Ein-Personen-Aufgabe wird separat ausgewiesen. Die Hauptmodelle LSTM haben zehn Trainingsseeds; der CfC nur einen unvollständigen Lauf. Paketverlust: jeweils nur Trainingsseed39, Streuung über drei Verlustmasken statt Trainingsseeds. Die bisherigen testbasiert ausgewählten Checkpoints bleiben eine Einschränkung. Keine unabhängigen zusätzlichen Testdaten.
''')
    for r in groups:
        if r['study']!='packet_loss' or r['loss_rate']==0:
            print(json.dumps(r),flush=True)


if __name__=='__main__':main()
