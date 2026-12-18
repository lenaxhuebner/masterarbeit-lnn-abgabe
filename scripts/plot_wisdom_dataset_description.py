"""Describe the used WISDOM subset and cached 50x50 inputs; PDF output only."""
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/lnn_har_matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/wisdom/original_code_50x50"
OUT = ROOT / "figures/wisdom/dataset_description"
LABELS = ["Leerer Raum", "Stehen", "Sitzen", "Aufstehen /\nHinsetzen", "Springen", "Gehen"]
COLORS = ["#2378a5", "#d38b32", "#52916b"]


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size":10, "pdf.fonttype":42, "axes.spines.top":False,
                         "axes.spines.right":False})
    m = json.loads((DATA / "manifest.json").read_text())
    audit = json.loads((ROOT / "results/wisdom/timestamp_audit/audit.json").read_text())
    counts = np.zeros((6,3),dtype=int)
    for f in m["files"]:
        counts[f["label"],f["file_id"]%3] += f["windows"]
    assert counts.sum() == m["total_windows"]
    arrays,labels,splitnames,ids=[],[],[],[]
    for split in ("train","validation","test"):
        y=np.load(DATA/f"{split}_y.npy").argmax(1)
        with np.load(DATA/f"{split}_provenance.npz") as z:
            arrays.append(z["local_timestamp_us"].copy())
            ids.append(z["window_id"].copy())
        labels.append(y);splitnames.extend([split]*len(y))
    times=np.concatenate(arrays); y=np.concatenate(labels)
    dt=np.diff(times,axis=1)/1000
    duration=(times[:,-1]-times[:,0])/1e6
    assert np.all(dt>0) and len(np.unique(np.concatenate(ids)))==len(y)

    fig,axes=plt.subplots(1,2,figsize=(11.8,4.8),gridspec_kw={"width_ratios":[1.35,1]})
    bottom=np.zeros(6)
    for k,name in enumerate(("Labor","Parkplatz","Flur")):
        axes[0].bar(np.arange(6),counts[:,k],bottom=bottom,color=COLORS[k],label=name)
        bottom+=counts[:,k]
    for i,n in enumerate(bottom):axes[0].text(i,n+35,f"{int(n):,}".replace(",","."),ha="center",fontsize=9)
    axes[0].set_xticks(range(6),LABELS,rotation=20,ha="right")
    axes[0].set(ylabel="Anzahl nicht überlappender 50-Paket-Fenster",ylim=(0,3100),title="Sechs Klassen an drei Aufnahmeorten")
    axes[0].legend(frameon=False,ncols=3,fontsize=8);axes[0].grid(axis="y",alpha=.2)
    axes[1].axis("off")
    blocks=[("18 verwendete Rohaufnahmen",f"{audit['valid_iq_packets']:,} gültige IQ-Pakete".replace(",",".")),
            ("Aufbereitung", "Amplitude aus CSI · 50 ausgewählte Kanäle\nRandpakete entfernen · Original-Clipping"),
            ("15.167 Eingabefenster", "Je 50 Pakete × 50 Amplituden\nNative Paketzeitstempel parallel erhalten"),
            ("Bisherige Fensteraufteilung", "12.285 Training · 1.365 Validierung · 1.517 Test\nFenster derselben Aufnahme in mehreren Splits")]
    for j,(title,body) in enumerate(blocks):
        pos=.91-j*.24
        axes[1].text(.5,pos,title+"\n"+body,ha="center",va="center",fontsize=10,
                     transform=axes[1].transAxes,bbox={"boxstyle":"round,pad=.6","fc":"#edf3f7","ec":"#a6bac7"})
        if j<3:axes[1].annotate("",xy=(.5,pos-.15),xytext=(.5,pos-.08),xycoords="axes fraction",arrowprops={"arrowstyle":"->","color":"#536773"})
    fig.suptitle("WISDOM: der in unseren Experimenten verwendete HAR-Teilbestand",fontsize=13)
    fig.text(.5,.005,"Je Klasse eine Aufnahme pro Ort. Keine verlässlichen Personenlabels im verwendeten Bestand; kein personenbezogener Split.\nDie Übersicht beschreibt die 18 verwendeten Aufnahmen, nicht den vollständigen WISDOM-Datensatz.",ha="center",fontsize=8)
    fig.tight_layout(rect=(0,.07,1,.94));save(fig,"wisdom_dataset_overview")

    fig,axes=plt.subplots(1,2,figsize=(10.8,4.5))
    bins=np.geomspace(dt.min(),dt.max(),70)
    axes[0].hist(dt.ravel(),bins=bins,weights=np.full(dt.size,100/dt.size),color=COLORS[0],edgecolor="none")
    axes[0].set_xscale("log")
    median=float(np.median(dt));avg=float(dt.mean())
    axes[0].axvline(median,color="#a14934",ls="--",label=f"Median: {median:.2f} ms")
    axes[0].axvline(avg,color="#333333",ls=":",label=f"Mittelwert: {avg:.2f} ms")
    axes[0].set(xlabel="Paketabstand Δt (ms; logarithmisch)",ylabel="Anteil aller inneren Intervalle (%)",title="Deutlich unregelmäßige Empfangsabstände")
    axes[0].legend(fontsize=8,frameon=False);axes[0].grid(axis="y",alpha=.2)
    axes[1].boxplot([duration[y==i] for i in range(6)],tick_labels=LABELS,showfliers=False,
                    patch_artist=True,boxprops={"facecolor":"#c9dfe9"},medianprops={"color":"#a14934"})
    axes[1].tick_params(axis="x",rotation=25)
    axes[1].set(ylabel="Zeit vom ersten bis zum letzten Paket (s)",title="50 Pakete bedeuten keine feste Fensterdauer")
    axes[1].grid(axis="y",alpha=.2)
    fig.suptitle("Zeitstruktur aller 15.167 verwendeten 50-Paket-Fenster",fontsize=13)
    fig.text(.5,.005,"Nur Intervalle innerhalb der Fenster; keine Differenzen über Aufnahmegrenzen. Zeitquelle: lokaler Empfangszähler in µs.\nBox: 25.–75. Perzentil; Linie: Median; Whisker: 1,5×IQR, Ausreißer ausgeblendet. Empfangslücken sind keine nachgewiesenen Paketverluste.",ha="center",fontsize=8)
    fig.tight_layout(rect=(0,.1,1,.94));save(fig,"wisdom_sampling_and_window_duration")

    # Representative training example: walking window closest to class-median duration.
    train_y=labels[0];train_t=arrays[0];walking=np.flatnonzero(train_y==5)
    walkduration=(train_t[walking,-1]-train_t[walking,0])/1e6
    i=int(walking[np.argmin(abs(walkduration-np.median(walkduration)))])
    x=np.load(DATA/"train_x.npy",mmap_mode="r")[i]
    t=(train_t[i]-train_t[i,0])/1e6
    fig,axes=plt.subplots(2,1,figsize=(9.5,5.8),gridspec_kw={"height_ratios":[2,1]})
    im=axes[0].imshow(x.T,aspect="auto",origin="lower",interpolation="nearest",cmap="viridis",extent=(-.5,49.5,-.5,49.5))
    axes[0].set(xlabel="Paketindex",ylabel="Ausgewählter Kanalindex",title="Ein Modellinput: 50 Pakete × 50 Amplitudenwerte (Klasse Gehen)")
    fig.colorbar(im,ax=axes[0],label="Amplitude nach Original-Clipping",pad=.02)
    axes[1].plot(range(1,50),np.diff(t)*1000,"o-",color=COLORS[0],lw=1,ms=3)
    axes[1].set(xlabel="Paketindex k",ylabel="Δt zum Vorgänger (ms)",xlim=(-.5,49.5))
    axes[1].grid(alpha=.2)
    fig.text(.5,.005,f"Beispiel aus dem Training, Fenster-ID {ids[0][i]}; tatsächliche Dauer: {t[-1]:.3f} s.\nDie Matrix enthält Amplituden; der Zeitvektor wird separat für CfC/LTC bereitgestellt. Keine Modellvorhersagen dargestellt.",ha="center",fontsize=8)
    fig.tight_layout(rect=(0,.08,1,1));save(fig,"wisdom_input_window_example")
    # Match the user's LaTeX linewidth exactly. Matplotlib uses 72 pt/in;
    # TeX uses 72.27 pt/in, hence this conversion for a physical 12-TeX-pt font.
    tex12 = 12*72/72.27
    with plt.rc_context({"font.family":"serif", "font.serif":["cmr10"],
                         "mathtext.fontset":"cm", "font.size":tex12,
                         "axes.labelsize":tex12,"xtick.labelsize":tex12,
                         "ytick.labelsize":tex12,"axes.formatter.use_mathtext":True,
                         "axes.unicode_minus":False,"pdf.fonttype":42}):
        fig,ax=plt.subplots(figsize=(15/2.54,5/2.54))
        ax.plot(range(1,50),np.diff(t)*1000,"o-",color="#4664AA",lw=1,ms=2.7)
        # The bundled Computer Modern font has no Unicode umlaut; construct
        # the accent with Computer Modern mathtext rather than a fallback font.
        ax.set(xlabel=r"Paketindex $k$",ylabel=r"$\Delta t$ zum Vorg$\ddot{\mathrm{a}}$nger"+"\nin ms",
               xlim=(0,50),xticks=np.arange(0,51,10))
        ax.grid(alpha=.2,linewidth=.5)
        fig.subplots_adjust(left=.145,bottom=.29,right=.985,top=.965)
        fig.canvas.draw()
        renderer=fig.canvas.get_renderer()
        for label in (ax.xaxis.label,ax.yaxis.label):
            bounds=label.get_window_extent(renderer)
            assert bounds.x0>=0 and bounds.y0>=0 and bounds.x1<=fig.bbox.width and bounds.y1<=fig.bbox.height, "Clipped axis label"
        # No tight bounding box: keep the PDF page exactly 15 cm wide.
        fig.savefig(OUT/"wisdom_delta_t_example.pdf",bbox_inches=None,pad_inches=0)
        plt.close(fig)
    stats={"scope":"18 used recordings; original 50x50 preparation; descriptive only, no model evaluation",
           "windows":len(y),"windows_by_class_and_location":counts.tolist(),"location_order":["lab","parking","corridor"],
           "dt_ms":{"median":median,"mean":avg,"p95":float(np.quantile(dt,.95)),"maximum":float(dt.max())},
           "duration_seconds":{"median":float(np.median(duration)),"p05":float(np.quantile(duration,.05)),"p95":float(np.quantile(duration,.95))},
           "example_training_window_id":int(ids[0][i]),"example_duration_seconds":float(t[-1]),
           "delta_t_figure":{"width_cm":15,"height_cm":5,"font":"Computer Modern Roman",
                             "font_size_tex_pt":12,"font_size_pdf_pt":tex12},
           "pdf_files":[p.name for p in sorted(OUT.glob("*.pdf"))]}
    (OUT/"description_statistics.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(json.dumps(stats,indent=2))


if __name__=="__main__":main()
