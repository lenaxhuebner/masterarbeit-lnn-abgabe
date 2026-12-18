"""Finish verification/reporting automatically after both authorized jobs.

This process watches only this experiment's queue and files; no training is
restarted, no hyperparameters are selected, and no external messages are sent.
"""
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/wisdom/liquid_comparison"


def status(value):
    temp = OUT / "finalization_status.json.tmp"
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(OUT / "finalization_status.json")


def verify_exports():
    import numpy as np
    import tensorflow as tf
    import wisdom_liquid_tf
    data = ROOT / "data/processed/wisdom/paper_shape_100x48"
    x = np.load(data / "test_x.npy", mmap_mode="r")[:8]
    with np.load(data / "test_provenance.npz") as p:
        times = p["local_timestamp_us"][:8]
    dt = np.zeros(times.shape)
    dt[:, 1:] = np.diff(times, axis=1) / 1e6
    for folder, model_folder in [("cfc_ncp_70_paper100x48_seconds_seed1", "cfc_ncp_70"),
                                 ("ltc_70_35_paper100x48_seconds_seed1", "ltc_70_35")]:
        run = ROOT / "results/wisdom/runs" / folder
        check = run / "reload_verification.json"
        if check.exists() and json.loads(check.read_text()).get("saved_model_reload_passed"):
            continue
        model = tf.keras.models.load_model(run / model_folder, compile=False)
        probabilities = model({"amplitudes": x, "delta_seconds": dt.astype(np.float32)[..., None]}, training=False).numpy()
        with np.load(run / "test_predictions.npz") as p:
            expected = p["probabilities"][:8]
        error = float(np.max(np.abs(probabilities - expected)))
        assert error < 1e-4 and np.isfinite(probabilities).all()
        check.write_text(json.dumps({"saved_model_reload_passed": True, "examples": 8,
            "max_probability_error": error, "tolerance": 1e-4,
            "scope": "Serialization check against existing predictions, no new performance selection"}, indent=2) + "\n")
        del model
        tf.keras.backend.clear_session()


def write_report():
    report = json.loads((OUT / "comparison.json").read_text())
    lines = ["# Abgeschlossener WISDOM-Modellvergleich", "",
             "Alle vier Modelle wurden mit Seed1 auf identischen 100 × 48-Fenstern",
             "trainiert. Test: dieselben 758 Fenster und dieselbe Reihenfolge.", "",
             "| Modell | Test-Accuracy | Macro-F1 | Epochen | Ausgewertete Epoche |",
             "|---|---:|---:|---:|---:|"]
    for row in report["runs"]:
        lines.append(f"| {row['model']} | {100 * row['accuracy']:.2f} % | {100 * row['macro_f1']:.2f} % | {row['epochs']} | {row['evaluated_epoch']} |")
    lines += ["", "Die gespeicherten Vorhersagen wurden unabhängig in Accuracy, Macro-F1 und",
              "Konfusionsmatrizen umgerechnet. Das Datenmanifest und die Testlabels stimmen",
              "für alle Modelle exakt überein. CfC-NCP- und LTC-Modellexporte wurden durch",
              "erneutes Laden und Abgleich mit vorhandenen Vorhersagen geprüft.", "",
              "Dies ist ein erster direkter Vergleich ohne eigene Hyperparameterabstimmung.",
              "Parameterzahlen und Architekturen unterscheiden sich; zeitbewusste Modelle",
              "erhalten zusätzlich echte Paketabstände. Kein LOSO- oder Mehr-Seed-Ergebnis.", "",
              "[Versuchsprotokoll](README.md), [Vergleich als JSON](comparison.json),",
              "[Vergleich als CSV](comparison.csv).", ""]
    (OUT / "RESULTS.md").write_text("\n".join(lines))


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
    status({"stage": "waiting_for_training", "pid": os.getpid()})
    while True:
        queue = OUT / "status.json"
        if queue.exists():
            state = json.loads(queue.read_text())
            if state["stage"] == "failed":
                raise RuntimeError("Training queue failed; inspect its saved logs")
            if state["stage"] == "completed":
                break
        time.sleep(20)
    status({"stage": "verifying_predictions_and_exports", "pid": os.getpid()})
    subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/summarize_wisdom_models.py")], cwd=ROOT, check=True)
    verify_exports()
    write_report()
    status({"stage": "completed", "pid": os.getpid(), "report": str(OUT / "RESULTS.md")})
    print("Completed prediction verification, export checks and results report.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        status({"stage": "failed", "pid": os.getpid(), "error": traceback.format_exc()})
        raise
