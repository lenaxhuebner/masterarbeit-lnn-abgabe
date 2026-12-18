"""Exploratory train/validation-only diagnostics; no neural training or test access.

Run from the repository root with .venv/bin/python. Existing preprocessing and
splits are retained. Static probes are fixed ExtraTrees models, not tuned models.
Absolute amplitude units and accuracy levels are not comparable across datasets.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/lnn_har_matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/wisdom/amplitude_time_comparison"
FIG = ROOT / "figures/wisdom/amplitude_time_comparison"
COLORS = {"WISDOM": "#2378a5", "GJWiFi E1": "#c9652a"}
NAMES = {"WISDOM": ["empty", "standing", "sitting", "sittingupdown", "jumping", "walking"],
         "GJWiFi E1": ["no movement", "falling", "walking", "turning", "sit/stand transition", "pick up pen"]}


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def summary(x):
    x = np.asarray(x)
    return {"n": int(x.size), "mean": float(np.mean(x)), "median": float(np.median(x)),
            "p05": float(np.quantile(x, .05)), "p95": float(np.quantile(x, .95)),
            "p99": float(np.quantile(x, .99)), "max": float(np.max(x))}


def ecdf(ax, values, label, color):
    y = np.sort(values)
    # Bound the plotting cost, retaining the extremes.
    i = np.unique(np.linspace(0, len(y)-1, min(len(y), 6000)).astype(int))
    ax.plot(y[i], (i+1)/len(y), label=label, color=color, lw=2)


def records(name, *, gj_unfiltered=False):
    if name == "WISDOM":
        root = ROOT / "data/processed/wisdom/original_code_50x50"
        for split in ("train", "validation"):
            x = np.load(root / f"{split}_x.npy", mmap_mode="r")
            y = np.load(root / f"{split}_y.npy").argmax(1)
            with np.load(root / f"{split}_provenance.npz") as p:
                times = p["local_timestamp_us"].copy()
                file_ids = p["file_id"].copy()
                window_ids = p["window_id"].copy()
                for i in range(len(x)):
                    t = times[i].astype(float) / 1e6
                    yield {"split": split, "y": int(y[i]), "group": int(file_ids[i]) % 3,
                           "recording": str(file_ids[i]), "id": str(window_ids[i]),
                           "x": np.asarray(x[i], dtype=float), "t": t-t[0], "native_time": True}
    else:
        path = ROOT / "data/manifests/gjwifi/paper_6class/losocv/environment_1/fold_test_subject_01.csv"
        rows = list(csv.DictReader(path.open()))
        # Identical normalization to GJWiFiDataset.recording_minmax: bounds from
        # all windows in the manifest, even though test windows are never read.
        bounds = {}
        for r in rows:
            key = (r["signals_relative_path"], r["recording_id"])
            a, b = int(r["frame_start"]), int(r["frame_stop"])
            old = bounds.get(key, (a, b)); bounds[key] = min(a, old[0]), max(b, old[1])
        arrays, scales, raw_arrays = {}, {}, {}
        root = ROOT / "data/processed/gjwifi/paper_amplitude_hampel"
        for r in rows:
            if r["split"] == "test":
                continue
            for field in ("signals_relative_path", "times_relative_path"):
                if r[field] not in arrays:
                    arrays[r[field]] = np.load(root / r[field], mmap_mode="r")
            key = (r["signals_relative_path"], r["recording_id"])
            if key not in scales:
                a, b = bounds[key]; whole = np.asarray(arrays[key[0]][a:b],dtype=np.float32)
                lo = whole.min(0); span = whole.max(0)-lo; span[span < 1e-6] = 1.
                scales[key] = lo, span
            a, b = int(r["frame_start"]), int(r["frame_stop"])
            # Keep arithmetic float32 as in the actual model loader.
            lo, span = scales[key]
            signal = np.asarray(arrays[key[0]][a:b],dtype=np.float32)
            if gj_unfiltered:
                if key[0] not in raw_arrays:
                    raw_arrays[key[0]] = np.load(ROOT/"data/processed/gjwifi/log_amplitude"/key[0],mmap_mode="r")
                signal = np.expm1(np.asarray(raw_arrays[key[0]][a:b],dtype=np.float32))
            x = (signal-lo)/span
            t = arrays[r["times_relative_path"]][a:b].astype(float)
            yield {"split": r["split"], "y": int(r["label"]), "group": int(r["subject"]),
                   "recording": r["recording_id"], "id": r["window_id"], "x": x.astype(float), "t": t-t[0],
                   "native_time": r["timestamp_reconstructed"] == "0"}


def extract(name, *, gj_unfiltered=False):
    means, stds, timing, labels, splits, groups, ids, recs, native = [], [], [], [], [], [], [], [], []
    count = 0; sx = None; sx2 = None
    for r in records(name,gj_unfiltered=gj_unfiltered):
        x, t = r["x"], r["t"]; dt = np.diff(t)
        assert np.isfinite(x).all() and np.isfinite(t).all() and (dt > 0).all()
        means.append(x.mean(0)); stds.append(x.std(0))
        timing.append([t[-1], dt.mean(), dt.std(), np.median(dt), np.quantile(dt,.9), dt.max(), dt.std()/dt.mean()])
        labels.append(r["y"]); splits.append(r["split"]); groups.append(r["group"])
        ids.append(r["id"]); recs.append(r["recording"])
        native.append(r["native_time"])
        if r["split"] == "train":
            if sx is None: sx = np.zeros(x.shape[1]); sx2 = sx.copy()
            count += len(x); sx += x.sum(0); sx2 += (x*x).sum(0)
    mu = sx/count; sd = np.sqrt(np.maximum(sx2/count-mu*mu, 1e-12))
    d = {"mean": np.array(means), "std": np.array(stds), "timing": np.array(timing),
         "y": np.array(labels), "split": np.array(splits), "group": np.array(groups),
         "id": np.array(ids), "recording": np.array(recs), "mu": mu, "sd": sd, "native_time": np.array(native)}
    # Compare change magnitudes only in train-standardized coordinates; this
    # is an analysis scale, not a replacement for either model's preprocessing.
    val_edges_dt, val_edges_change, roughness, variation, durations = [], [], [], [], []
    examples = []
    walk = 5 if name == "WISDOM" else 2
    for r in records(name,gj_unfiltered=gj_unfiltered):
        if r["split"] != "validation": continue
        z = (r["x"]-mu)/sd; dt = np.diff(r["t"])
        change = np.sqrt(np.mean(np.diff(z, axis=0)**2, axis=1))
        v = np.mean(np.var(z, axis=0))
        roughness.append(float(np.mean(change**2)/(v+1e-12)))
        variation.append(float(v)); durations.append(r["t"][-1])
        # Native receive times only for gap/change relationships and examples.
        if r["native_time"]:
            val_edges_dt.append(dt); val_edges_change.append(change)
        if r["y"] == walk and r["native_time"]: examples.append((r, v))
    d.update(dt=np.concatenate(val_edges_dt), change=np.concatenate(val_edges_change),
             roughness=np.array(roughness), variation=np.array(variation), duration=np.array(durations))
    # Deterministic, label/outcome-independent selection within walking: closest
    # to median duration and temporal variance (sum of percentile distances).
    dur = np.array([r["t"][-1] for r,v in examples]); var = np.array([v for r,v in examples])
    ranks = lambda a: np.argsort(np.argsort(a))/max(len(a)-1,1)
    index = np.argmin(abs(ranks(dur)-.5)+abs(ranks(var)-.5))
    d["example"] = examples[index][0]
    mask = d["split"] == "validation"
    d["stats"] = {"train_windows": int((~mask).sum()), "validation_windows": int(mask.sum()),
                  "features": len(mu), "validation_dt_ms": summary(d["dt"]*1000),
                  "validation_native_timestamp_windows": int(np.sum(d["native_time"]&mask)),
                  "validation_reconstructed_timestamp_windows": int(np.sum(~d["native_time"]&mask)),
                  "validation_duration_s": summary(d["duration"]),
                  "validation_temporal_variance_train_standardized": summary(d["variation"]),
                  "validation_step_to_temporal_variance_ratio": summary(d["roughness"]),
                  "spearman_dt_vs_amplitude_change": float(spearmanr(d["dt"], d["change"]).statistic),
                  "example_id": d["example"]["id"], "example_recording": d["example"]["recording"]}
    print(name, json.dumps(d["stats"], indent=2), flush=True)
    return d


def probes(name, d):
    tr = d["split"] == "train"; va = ~tr
    features = {"mean": d["mean"], "std": d["std"],
                "mean+std": np.c_[d["mean"],d["std"]], "timing only": d["timing"]}
    result = []
    def fit(x, train, val, feature, protocol, group=""):
        model = ExtraTreesClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt",
                                    class_weight="balanced", random_state=42, n_jobs=4)
        model.fit(x[train],d["y"][train]); pred = model.predict(x[val])
        result.append({"dataset":name,"feature":feature,"protocol":protocol,"group":str(group),
                       "train_n":int(np.sum(train)),"eval_n":int(np.sum(val)),
                       "accuracy":float(accuracy_score(d["y"][val],pred)),
                       "macro_f1":float(f1_score(d["y"][val],pred,labels=range(6),average="macro",zero_division=0))})
    for key,x in features.items(): fit(x,tr,va,key,"existing validation")
    # A stricter exploratory control, drawn solely from the already visible
    # train+validation set. Fit only amplitude mean/std, with no timestamps.
    for g in np.unique(d["group"]):
        val = d["group"] == g
        fit(features["mean+std"],~val,val,"mean+std","leave location out" if name=="WISDOM" else "leave subject out",g)
    return result


def plot_signal_stats(data):
    fig, axes = plt.subplots(2,2,figsize=(11,7.6))
    for name,d in data.items():
        color=COLORS[name]
        ecdf(axes[0,0], d["dt"]*1000,name,color)
        ecdf(axes[0,1],d["duration"],name,color)
        ecdf(axes[1,0],d["variation"],name,color)
        # Quantile bins avoid arbitrary gap thresholds; do not interpolate data.
        bins=np.unique(np.quantile(d["dt"],np.linspace(0,1,13)))
        xs,ys=[],[]
        for a,b in zip(bins[:-1],bins[1:]):
            mask=(d["dt"]>=a)&(d["dt"]<=b)
            xs.append(np.median(d["dt"][mask])*1000);ys.append(np.median(d["change"][mask]))
        axes[1,1].plot(xs,ys,"o-",color=color,label=f"{name} (ρ={d['stats']['spearman_dt_vs_amplitude_change']:.2f})")
    specs=[("Paketabstände", "Δt (ms; logarithmisch)", "Anteil ≤ x"),
           ("Tatsächliche Dauer der Modellfenster", "Erstes bis letztes Paket (s)", "Anteil ≤ x"),
           ("Amplitudenänderung innerhalb eines Fensters", "Mittlere Kanalvarianz (Trainings-SD²)","Anteil ≤ x"),
           ("Größere Zeitlücke → größere Amplitudenänderung?", "Δt-Binmedian (ms; logarithmisch)","Median RMS-Änderung (Trainings-SD)")]
    for ax,(title,x,y) in zip(axes.flat,specs):
        ax.set(title=title,xlabel=x,ylabel=y);ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0,0].set_xscale("log");axes[1,0].set_xscale("log");axes[1,1].set_xscale("log")
    fig.suptitle("WISDOM 50×50 und GJWiFi E1: vorhandene Validierungsdaten",fontsize=13)
    fig.text(.5,.005,"Abstands-/Änderungsanalyse nur native Zeitstempel. Andere Verteilungen: alle Validierungsfenster.\nUnterschiedliche Hardware/Vorverarbeitung/Fensterlängen; GJWiFi: Hampel + Aufnahme-MinMax, Zeiten teils aus Zähler/320 Hz.",ha="center",fontsize=8)
    fig.tight_layout(rect=(0,.05,1,.96));save(fig,"signal_and_timing_overview")


def plot_examples(data):
    fig,axes=plt.subplots(2,3,figsize=(12.5,6.6))
    for row,(name,d) in enumerate(data.items()):
        r=d["example"];z=(r["x"]-d["mu"])/d["sd"]
        # Pick three informative channels using TRAINING temporal variance only.
        tr=d["split"]=="train";energy=np.mean((d["std"][tr]/d["sd"])**2,axis=0)
        channels=np.argsort(energy)[-3:][::-1]
        for k,c in enumerate(channels):
            v=z[:,c];v=v-v.mean()
            axes[row,0].plot(r["t"],v,lw=1,label=f"Kanal {c}")
            axes[row,1].plot(np.linspace(0,r["t"][-1],len(v)),v,lw=1)
        axes[row,0].set(ylabel=f"{name}: Gehen\nZentrierte Amplitude (Trainings-SD)",xlabel="Gemessene Zeit (s)")
        axes[row,1].set(xlabel="Gleichmäßig verteilte Zeit (s)")
        axes[row,2].plot(np.arange(1,len(z)),np.diff(r["t"])*1000,color=COLORS[name],lw=1)
        axes[row,2].set(xlabel="Paketindex",ylabel="Δt (ms)")
        axes[row,0].legend(fontsize=7)
    for ax,title in zip(axes[0],("Native Paketzeitstempel","Gleiche Werte, gleichmäßige Zeitachse","Abstände aufeinanderfolgender Pakete")):ax.set_title(title,fontsize=10)
    for ax in axes.flat:ax.grid(alpha=.2)
    fig.suptitle("Gehen: Wie stark verändert die Zeitachse denselben Amplitudenverlauf?",fontsize=13)
    fig.text(.5,.01,"Je ein deterministisch gewähltes Validierungsfenster nahe der medianen Dauer und Varianz; keine Interpolation der Werte.\nKanalwahl über Trainingsvarianz; pro Fenster nur für diese Darstellung zentriert. Unterschiedliche Zeit- und Amplitudenbereiche.",ha="center",fontsize=8)
    fig.tight_layout(rect=(0,.06,1,.94));save(fig,"walking_time_axes")


def plot_profiles(data):
    fig,axes=plt.subplots(2,2,figsize=(13,6.4))
    for row,(name,d) in enumerate(data.items()):
        va=d["split"]=="validation"
        for col,kind in enumerate(("mean","std")):
            x=(d[kind]-d["mu"])/d["sd"] if kind=="mean" else d[kind]/d["sd"]
            centers=np.array([np.median(x[va&(d["y"]==y)],axis=0) for y in range(6)])
            ax=axes[row,col];limit=2 if kind=="mean" else 1.5
            im=ax.imshow(centers,aspect="auto",cmap="RdBu_r" if kind=="mean" else "viridis",
                         vmin=-limit if kind=="mean" else 0,vmax=limit)
            ax.set_yticks(range(6),NAMES[name],fontsize=8);ax.set_xlabel("Kanalindex (Hardware-spezifisch)")
            ax.set_title(f"{name}: {'Amplitudenmittelwert' if kind=='mean' else 'zeitliche Standardabweichung'}",fontsize=10)
            fig.colorbar(im,ax=ax,label="Trainings-SD",shrink=.85)
    fig.suptitle("Klassenprofile ohne Reihenfolge und ohne Zeitstempel",fontsize=13)
    fig.text(.5,.006,"Median über Validierungsfenster je Klasse; Skala aus Trainingspaketen. Kanäle und Klassen der Datensätze sind nicht identisch.",ha="center",fontsize=8)
    fig.tight_layout(rect=(0,.03,1,.95));save(fig,"class_amplitude_profiles")


def time_controls():
    rows=[]
    for folder,label in (("time_packet_loss","WISDOM: ohne Verlusttraining"),
                         ("loss_augmented_training/evaluation","WISDOM: mit Verlusttraining")):
        df=pd.read_csv(ROOT/f"results/wisdom/{folder}/results.csv")
        df=df[df.training_condition=="measured_seconds"]
        p=df.pivot(index=["seed","pattern","loss_rate","mask_seed"],columns="inference_policy",values="macro_f1").reset_index()
        p["delta_pp"]=(p.measured-p.constant)*100
        for (pattern,rate),g in p.groupby(["pattern","loss_rate"]):
            byseed=g.groupby("seed").delta_pp.mean()
            rows.append({"dataset":label,"pattern":"random" if pattern=="iid" else pattern,"rate":rate,"delta_f1_pp":byseed.mean(),
                         "sd":byseed.std(ddof=1),"control":"constant interval; fixed weights","unit":"training seed"})
    path=ROOT/"results/gjwifi/packet_loss"
    a=pd.read_csv(path/"e1_t04_seed1/packet_loss_subjects.csv")
    b=pd.read_csv(path/"e1_t04_seed1_cfc_compressed_time/packet_loss_subjects.csv")
    p=a[a.model=="cfc"].merge(b,on=["model","subject","loss_model","loss_rate"],suffixes=("_true","_closed"))
    p["delta_pp"]=100*(p.f1_macro_mean_true-p.f1_macro_mean_closed)
    for (pattern,rate),g in p.groupby(["loss_model","loss_rate"]):
        rows.append({"dataset":"GJWiFi E1","pattern":"block" if pattern=="burst" else "random","rate":rate,
                     "delta_f1_pp":g.delta_pp.mean(),"sd":g.delta_pp.std(ddof=1),
                     "control":"close simulated gaps; fixed weights; native jitter retained","unit":"held-out subject"})
    return pd.DataFrame(rows)


def plot_evidence(probe,control):
    fig,axes=plt.subplots(1,3,figsize=(14,4.7))
    features=["mean","std","mean+std","timing only"]
    for i,name in enumerate(COLORS):
        p=probe[(probe.dataset==name)&(probe.protocol=="existing validation")].set_index("feature").loc[features]
        axes[0].bar(np.arange(4)+(i-.5)*.35,p.macro_f1*100,width=.35,color=COLORS[name],label=name)
        native=p.loc["mean+std","macro_f1"]*100
        group=probe[(probe.dataset==name)&(probe.protocol!="existing validation")].macro_f1*100
        axes[1].plot([0,1],[native,group.mean()],"o-",color=COLORS[name],label=name)
        axes[1].scatter(np.ones(len(group)),group,color=COLORS[name],s=15,alpha=.5)
    axes[0].set_xticks(range(4),["Mittelwert","Streuung","Beides","Nur Zeit"],rotation=20)
    axes[0].set(ylabel="Macro-F1 (%)",title="Probe ohne Paketfolge",ylim=(0,102));axes[0].legend(fontsize=8)
    axes[1].set_xticks([0,1],["Bisherige\nValidierung","Gruppen getrennt\n(siehe Fußnote)"])
    axes[1].set(ylabel="Macro-F1 (%)",title="Mittelwert + Streuung",ylim=(0,102))
    for name in control.dataset.unique():
        p=control[(control.dataset==name)&(control.pattern.isin(["random","none"]))].sort_values("rate")
        axes[2].plot(p.rate*100,p.delta_f1_pp,"o-",label=name,lw=1.5)
    axes[2].axhline(0,color="gray",lw=.8)
    axes[2].set_ylim(-.5,.5)
    axes[2].set(xlabel="Zufällig entfernte Pakete (%)",ylabel="Echte Zeit minus Zeitkontrolle (F1-pp)",title="CfC: vorhandene Zeitablationen")
    axes[2].legend(fontsize=7)
    for ax in axes:ax.grid(axis="y",alpha=.2)
    fig.suptitle("Wie viel erklären Amplitudenstatistiken – und was belegt der Zeitvergleich?",fontsize=12)
    fig.text(.5,.005,"Links/Mitte: feste ExtraTrees-Proben (128 Bäume), keine Optimierung, nur Train/Validierung; unterschiedliche Original-Splits.\nMitte: WISDOM lässt einen Ort aus (3), GJWiFi eine Trainingsperson (9). Rechts: WISDOM-Validierung und vorhandene GJWiFi-LOSO-Testwerte.\nUnterschiedliche Zeitkontrollen und Modelle; kein direkter Effektgrößenvergleich. Positive Werte bedeuten einen Vorteil der echten Zeiten.",ha="center",fontsize=8)
    fig.tight_layout(rect=(0,.1,1,.94));save(fig,"amplitude_probes_and_time_controls")


def plot_filter_control(data,unfiltered):
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.5))
    for label,d,color,style in (("WISDOM (Originalpipeline)",data["WISDOM"],COLORS["WISDOM"],"-"),
                                 ("GJWiFi mit Hampel",data["GJWiFi E1"],COLORS["GJWiFi E1"],"-"),
                                 ("GJWiFi ohne Hampel",unfiltered,COLORS["GJWiFi E1"],"--")):
        y=np.sort(d["roughness"]);axes[0].plot(y,np.arange(1,len(y)+1)/len(y),style,color=color,label=label)
        # Ratios of nearby packet changes to total within-window variance are
        # dimensionless; larger ratios indicate less local smoothness.
        if label.startswith("GJWiFi"):
            dts=d["dt"];change=d["change"];bins=np.unique(np.quantile(dts,np.linspace(0,1,13)))
            x,y=[],[]
            for a,b in zip(bins[:-1],bins[1:]):
                m=(dts>=a)&(dts<=b);x.append(np.median(dts[m])*1000);y.append(np.median(change[m]))
            axes[1].plot(x,y,style+"o",color=color,label=label)
    axes[0].set(xlabel="Mittlere quadrierte Paketänderung / Fenstervarianz",ylabel="Anteil ≤ x",title="Lokale Glätte der Amplituden")
    axes[1].set(xlabel="Δt-Binmedian (ms)",ylabel="RMS-Amplitudenänderung (Trainings-SD)",title="GJWiFi: Kontrolle der Filterung")
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[1].xaxis.set_major_locator(plt.MaxNLocator(5))
    fig.suptitle("Sind glattere Kurven nur ein Effekt der Vorverarbeitung?",fontsize=12)
    fig.text(.5,.005,"Gleiche GJWiFi-Fenster und identische Aufnahme-MinMax-Grenzen; nur Hampel ausgelassen.\nTrainings-SD für jede Variante separat; WISDOM bleibt geclippt. Verschiedene Abtastraten/Fensterdauern bleiben ein Einfluss.",ha="center",fontsize=8)
    fig.tight_layout(rect=(0,.09,1,.94));save(fig,"preprocessing_smoothness_control")


def main():
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    data={name:extract(name) for name in COLORS}
    print("GJWiFi without Hampel control",flush=True)
    unfiltered=extract("GJWiFi E1",gj_unfiltered=True)
    rows=[]
    for name,d in data.items():
        print("Static probes:",name,flush=True);rows.extend(probes(name,d))
        np.savez_compressed(OUT/("wisdom_features.npz" if name=="WISDOM" else "gjwifi_features.npz"),
                            **{k:d[k] for k in ("mean","std","timing","y","split","group","id","recording","native_time")})
    probe=pd.DataFrame(rows);probe.to_csv(OUT/"static_probes.csv",index=False)
    controls=time_controls();controls.to_csv(OUT/"paired_time_controls.csv",index=False)
    stats={name:d["stats"] for name,d in data.items()}
    stats["GJWiFi E1 without Hampel"]=unfiltered["stats"]
    (OUT/"signal_statistics.json").write_text(json.dumps(stats,indent=2)+"\n")
    plot_signal_stats(data);plot_examples(data);plot_profiles(data);plot_evidence(probe,controls)
    plot_filter_control(data,unfiltered)
    print(probe.to_string(index=False),flush=True)
    print("Figures:",FIG,flush=True)


if __name__=="__main__":main()
