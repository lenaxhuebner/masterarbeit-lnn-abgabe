"""Compare a single amplitude channel on the exact packet-arrivals example."""
from pathlib import Path
import csv
import hashlib
import json
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/nfsfi-arrival-amplitude-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures/nfs_fi/packet_arrival_amplitude"
CACHE = ROOT / "data/processed/nfs_fi/ratio_features"
FONT = 12 * 72 / 72.27


def main():
    manifest = CACHE / "domain_01_samples.csv"
    with manifest.open() as handle:
        row = next(csv.DictReader(handle))
    assert row["sample_id"] == "domain=1|sample=0"
    start, stop = int(row["frame_start"]), int(row["frame_stop"])
    time_path = CACHE / row["times_relative_path"]
    times = np.asarray(np.load(time_path, mmap_mode="r")[start:stop], dtype=float).copy()
    times -= times[0]
    n = len(times)
    assert n == int(row["frame_count"]) == 51 and np.all(np.diff(times) > 0)
    mat_path = ROOT / "data/raw/nfs_fi/official_processed_demo/Domain1_for_py_dataset.mat"
    mat = loadmat(mat_path)
    x = mat["data"][0, 0]
    assert int(np.argmax(mat["label"][0, 0])) == int(row["label"]) == 0
    assert np.all(x[n:] == -1)
    delta = np.r_[0, np.diff(times)]
    expected = np.column_stack([
        f(delta * 10 / 2 ** (2 * k / 16))
        for k in range(1, 9) for f in (np.sin, np.cos)])
    assert np.max(np.abs(x[:n, :16] - expected)) < 1e-5
    # Official amplitude block is columns 19:136; first subcarrier is column 19.
    amplitude = x[:n, 19].copy()
    uniform = np.linspace(0, times[-1], n)
    assert times[0] == uniform[0] and times[-1] == uniform[-1]
    assert np.isfinite(amplitude).all()
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
        "font.size": FONT, "axes.labelsize": FONT, "axes.titlesize": FONT,
        "xtick.labelsize": FONT, "ytick.labelsize": FONT,
        "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
        "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 1, figsize=(15 / 2.54, 8 / 2.54), sharex=True, sharey=True)
    titles = [r"Tats$\ddot{\mathrm{a}}$chliche Paketabst$\ddot{\mathrm{a}}$nde",
              r"Konstante Paketabst$\ddot{\mathrm{a}}$nde"]
    for ax, clock, title in zip(axes, (times, uniform), titles):
        ax.plot(clock, amplitude, color="#0072B2", lw=1, marker="o", ms=3)
        ax.set_title(title, loc="left", pad=5)
        ax.set_xlim(-.025, times[-1] + .025)
        ax.set_xticks([0, .5, 1, 1.5])
        ax.grid(alpha=.2, linewidth=.5)
        ax.set_yticks([.06, .10, .14])
    axes[-1].set_xlabel("Zeit seit erstem Paket in s")
    fig.supylabel("Vorverarbeitete Amplitude", x=.025, y=.55, fontsize=FONT)
    fig.subplots_adjust(left=.145, right=.985, bottom=.19, top=.92, hspace=.50)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for item in fig.findobj(Text):
        if item.get_visible() and item.get_text():
            box = item.get_window_extent(renderer)
            assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.width and box.y1 <= fig.bbox.height, item.get_text()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "nfsfi_subcarrier_real_vs_uniform.pdf", bbox_inches=None, pad_inches=0)
    plt.close(fig)
    with (OUT / "sequence_values.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(["packet_index", "real_time_seconds", "uniform_time_seconds", "amplitude"])
        writer.writerows(zip(range(n), times, uniform, amplitude))
    sources = [manifest, time_path, mat_path, ROOT / "scripts/visualize_nfsfi_demo.py", Path(__file__)]
    metadata = {
        "sample": row, "subcarrier_1based": 1, "mat_feature_column_0based": 19,
        "reference_figure": "figures/nfs_fi/official_demo_packet_arrivals.pdf",
        "uniform_interval_seconds": float(uniform[1]), "duration_seconds": float(times[-1]),
        "uniform_clock": "linspace over the same sequence duration; not the training-set time constant",
        "amplitudes": "Identical official preprocessed values, no additional normalization or interpolation",
        "lines": "Connect measured samples; no reconstructed measurements",
        "width_cm": 15, "height_cm": 8, "font": "Computer Modern Roman", "font_size_tex_pt": 12,
        "sources_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    }
    (OUT / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(OUT / "nfsfi_subcarrier_real_vs_uniform.pdf")
    print(f"{n} packets, {times[-1]:.6f} seconds, uniform dt {uniform[1]*1000:.3f} ms")


if __name__ == "__main__":
    main()
