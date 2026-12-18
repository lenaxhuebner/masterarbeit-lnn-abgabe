# WiMANS: CfC anstelle des LSTM

Direkter Vergleich mit der abgeschlossenen Original-LSTM-Reproduktion in
`../reproduction/`. Modell: `src/models/wimans_cfc.py`, Klasse `WiMANSCfC`.

Architektur: BatchNorm(270) → AvgPool(10,10) → CfCCell(270,512) → Linear(512,54).
Die CfCCell stammt wie im Projekt aus ncps 1.0.1; Modus `default`,
`lecun_tanh`, ein Backbone-Layer mit 128 Einheiten, kein Dropout,
keine zusätzliche LSTM-Gedächtniszelle und keine Attention.
512 Zustandswerte erhalten die Breite des LSTM, aber nicht dessen
Parameterzahl. `metadata.json` hält die tatsächliche Parameterzahl fest.

Zeitabstand: konstant **Δt=1 pro gepooltem Schritt**, eine normierte
Indexeinheit, keine aus Rohdaten gemessene Zeit. Wie beim LSTM werden das
vordere Padding und alle 300 gepoolten Schritte ohne Maske verarbeitet.
Der versteckte Zustand startet für jedes Fenster bei null.

Alle anderen Einstellungen bleiben beim Originalprotokoll: Classroom,
5 GHz, Activity, 1.504/377 Aufnahmen mit exakt demselben gespeicherten Split,
Seeds 39–48, 200 Epochen pro Seed, Batch 128, Adam 0,001, gewichtete BCE
mit pos_weight=6 und Schwelle 0,5. Auch die methodisch eingeschränkte
Auswahl nach bester Test-Accuracy bleibt für diesen direkten Vergleich erhalten.

Der offizielle Modell- und Trainingscode bleibt unverändert. Der Wrapper
setzt seine Modellklasse nur zur Laufzeit auf den CfC-Adapter. Für die
CfC wird die gemeinsame Zelle mit torch.compile kompiliert, die Zeitschleife
läuft außerhalb der Kompilierung. Dadurch wird kein riesiger, über 300
Schritte entrollter Compilergraph erzeugt. Das kann andere Laufzeiten als
beim LSTM verursachen; die Trainingszeit ist kein isolierter Architekturbenchmark.

```bash
# Vollständiger Vergleich mit zehn Wiederholungen
data/processed/wimans/env/bin/python -u scripts/run_wimans_reproduction.py --model CfC

# Synthetischer GPU-Funktionstest, keine Benchmark-Ergebnisse
data/processed/wimans/env/bin/python -u scripts/run_wimans_reproduction.py --model CfC --smoke

# Fortschritt des gestarteten Hintergrundlaufs
tail -f results/wimans/cfc_comparison/train.log
cat results/wimans/cfc_comparison/status.json
```

`result.json` und `comparison.json` entstehen erst nach allen zehn Läufen.
Beste Gewichte werden je Wiederholung unter `best_repeat_*.pt` gespeichert.
`epochs.log`, `split.json`, `metadata.json` und `pip_freeze.txt` dokumentieren
Verlauf und Herkunft. Vorhandene abschließende Ergebnisse werden nicht überschrieben.
