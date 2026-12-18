# SiMWiSense: Reproduktion der HAR-CNN-Baseline

**Archivierter Versuch, beendet am 21.10.2026:** Alle laufenden SiMWiSense-
Queues und Downloads wurden gestoppt. Rohdaten und aufbereitete Datendateien
unter `data/raw/simwisense` und `data/processed/simwisense` wurden gelöscht.
Code, Ergebnisse, Logs, Checkpoints und Split-CSVs bleiben erhalten;
Datenmetadaten wurden nach `data_provenance` gesichert. Umfang:
`data_deletion.json`, Prozessabbruch: `cancellation.json`.
Der gemischte Vergleich wurde nicht trainiert. Keine Queue automatisch neu
starten; die folgenden Abschnitte dokumentieren die bisherigen Versuche.

Direkter Paperabgleich: [PAPER_COMPARISON.md](PAPER_COMPARISON.md).
Aktueller Modellvergleich: [LSTM.md](LSTM.md), mit unserem vorhandenen MLP–LSTM
auf denselben Eingabedaten und gespeicherten Splits. Der abgeschlossene CNN-Lauf
bleibt als Referenz erhalten.
Fig.12 Classroom/M1 liegt grafisch bei ca.97,7%; die98,66% aus Fig.14
gehören zuM2. Grafiken und Textmittelwerte sind nicht vollständig konsistent;
deshalb keine vermeintlich exakte M1-Zielzahl aus einem anderen Versuch ableiten.

**Abgeschlossen:** ausgewählter Classroom/M1/242-CNN-Versuch erfolgreich
trainiert und getestet. Test-Accuracy **97,7577 %**, Macro-F1 **97,2493 %**,
Weighted-F1 **97,7500 %** auf **19.712** der19.749 Testfenster (Original-
Generator verwirft den letzten unvollständigen Batch). EarlyStopping nach
12 Epochen; niedrigster Val-Loss und gewählter Checkpoint aus Epoche8.
Ergebnisse: `runs/Classroom_m1_242_seed42/results.json`.

Nach Ende des Trainings verhinderte ein NumPy-float32-JSON-Fehler zunächst
nur die Historienausgabe und anschließende Testauswertung. Der Serializer
wurde korrigiert. `scripts/evaluate_simwisense_checkpoint.py` stellte die
Historie aus den vollständigen Epochenmetriken wieder her und wertete den
vorhandenen besten Checkpoint auf dem unveränderten Testsplit aus. **Kein
erneutes Training**, kein neuer Split und keine geänderte Modellauswahl.
Checkpoint-Hash in results.json; Lauf und Queue stehen auf completed.

Das Resultat liegt in der Größenordnung der Paper-HAR-CNN-Ergebnisse,
ist aber wegen des nicht veröffentlichten exakten Train/Val-Splits und der
oben dokumentierten Indexrundung keine Zusage numerisch identischer Reproduktion.

Der am 19.10.2026 gestartete Referenzversuch verwendet folgende Auswahl:
**fine_grained, Classroom, EmpfängerM1, 242 Unterträger, 20 Klassen**.
Pro Fenster wird die Aktivität der räumlich zugeordneten Zielperson erkannt;
die beiden anderen Personen führen währenddessen weitere Aktivitäten aus.
Kein FREL/Few-shot-Versuch, kein Personenzuordnungsmodell und noch kein LSTM/CfC.

## Originalgrundlage

- Paper: https://doi.org/10.1109/WoWMoM57956.2023.00019,
  AbschnittIV.B/Fig.12 für die CNN-Aktivitätsklassifikation.
- Autorencode: https://github.com/kfoysalhaque/SiMWiSense,
  Commit `b15c2548c22c7bbdf8fc78c60397c4d75aa9a237`.
- `Python_Code/baseline_fine_grained.py`, `dataGenerator.py` und
  `Matlab_code/CSI_extractor_SimWiSense.m`,
  `csi2batches_SimWiSense_fine_grained.m`.
- Unveränderte Quellen lokal unter
  `results/dataset_search/after_wimans/round3/SiMWiSense`.

## Datenzugang und Aufbereitung

Das Originalarchiv `Data.zip` umfasst **204.707.300.151 Byte** (ca.191GiB),
1715 ZIP-Einträge. Es enthält PCAPs und leere Verzeichnisse, **keine fertigen
MAT-Fenster oder Split-CSVs**. Kitchen fehlt im Archiv; Classroom und Office
sind vorhanden. Der ausgewählte Classroom/M1-Versuch ist deshalb konkret
aus dem verfügbaren Bestand gewählt, keine Zusage aller Paperumgebungen.

HTTP-Range-Zugriff bestätigt. Nur der Index (ca.243KB) sowie die zwanzig
benötigten Klassen-PCAPs werden übertragen, zusammen ca.12,24GB komprimiert.
Kein vollständiger Archivdownload. Jeweils ein PCAP wird entpackt, gegen
ZIP-CRC und Größe geprüft, dekodiert und in kompakte Fenster überführt.
SHA256 und Herkunft werden pro Aufnahme gespeichert. Roh-PCAPA bleibt als
Referenz erhalten; neu erzeugte temporäre RohdateienB–T werden nach erfolgreicher
Aufbereitung entfernt, um mit dem vorhandenen Speicher auszukommen.

Nexmon4366c0/80MHz wird mit csiread1.4.1 dekodiert. Als unabhängige Kontrolle
wurde die **tatsächliche C-Dekodierfunktion der Autoren** ohne den MATLAB-MEX-
Wrapper kompiliert. Die ersten100 Pakete von A stimmen über alle256 komplexen
Unterträger arraygenau mit csiread überein. Vollständige A-Aufnahme:

- 1.123.914 CSI-Pakete, 819,170s zwischen erstem und letztem Paket;
- typische PCAP-Zeitdifferenz0,647ms, p99≈1,900ms, Maximum5,157s;
- keine nichtpositiven Zeitdifferenzen in dieser Aufnahme;
- Archiv-CRC/Dateigröße stimmen, SHA256 in `A_report.json`.

Es handelt sich um **PCAP-Aufnahmezeiten**, nicht nachgewiesen synchronisierte
UTC- oder unabhängig kalibrierte Funkhardwarezeiten. Keine ursprüngliche
Verlustquote aus den Lücken allein abgeleitet. Die Autorenbezeichnung
„50 Pakete=0,1s“ wird nicht als garantierte tatsächliche Fensterdauer übernommen.

Originalverarbeitung erhalten: Nichtnull-Unterträger MATLAB7:128,132:251;
50 aufeinanderfolgende Pakete pro Fenster; Real- und Imaginärteil als zwei
Eingangskomponenten. Kein Zeit-Resampling, kein Doppler und keine neue Filterung.
Zeitwerte und Anfangspaketindizes werden zusätzlich gespeichert, obwohl sie
der Original-CNN nicht verwendet.

M1-Aufteilung gemäß Originalformel `a=length(csi)/814`: Train aus5–180,
Test aus180–240, jeweils in Paketindizes umgerechnet; Randfenster wie im
Original durch Schleife `i=5:num_image-5` verworfen. Die beiden verwendeten
Paketmengen sind damit disjunkt. Diese proportionalen Indexgrenzen sind
**keine nach Zeitstempeln exakt bestimmten Sekundengrenzen**.

Original-MATLAB nutzt teils nichtganzzahlige Kolon-Indizes. Die Python-
Übersetzung legt die Rundung auf den nächsten positiven Integer explizit fest
und verwendet die Länge der Kolonfolge; MATLAB wurde hier nicht ausgeführt.
Diese mögliche Grenzabweichung ist im Reproduktionsprotokoll ausgewiesen.

## Training und dokumentierte Anpassungen

Originalmodell und Trainingsfunktion werden übernommen:

- Input50×242×2; vier Conv2D-Schichten mit64 Kanälen, BatchNorm/ReLU,
  MaxPooling, Flatten, Dense20; **1.971.604 Parameter**.
- Adam0.01, Batch64, maximal15 Epochen.
- Bestes Modell nach Val-Loss; EarlyStopping min_delta0.05/patience10;
  ReduceLROnPlateau patience15/factor0.5/min_lr0.0001.
- Anschließend Testauswertung des gespeicherten besten Modells.
- Originalgenerator wertet nur vollständige64er-Batches aus. Das bleibt
  erhalten; ausgewertete und gesamte Testanzahl werden getrennt berichtet.

Anpassungen:

1. Python3.11/TensorFlow2.15.1 in der vorhandenen isolierten Umgebung
   `results/deepseg/setup/venv` wiederverwendet; Projekt-venv nicht verändert.
   Neue Abhängigkeiten: csiread, pandas, Matplotlib, seaborn.
2. Ein inzwischen entfernter, **ungenutzter** sklearn-Import wird aus einer
   separaten Kopie entfernt. Vollständiger Diff im Laufverzeichnis.
3. Statt tausender MATs verwendet derselbe Originalgenerator einen Arraycache
   mit denselben float32-Modellinputs. Die originale MAT-Ladefunktion wird an
   ersten/mittleren/letzten echten Fenstern aller20 Klassen beider Splits
   gegengeprüft, bevor volles Training startet.
4. Originale Train/Val-Erzeugung zieht80/20 pro Fenster ohne festen RNG und
   ohne feste Dateireihenfolge. Hier wird derselbe Bernoulli-Split mit Seed42
   und dokumentierter Dateireihenfolge fixiert. **Kein behaupteter exakter
   Autoren-Split.** Gemeinsame längere Aufnahme in Train/Val bleibt wie im
   Original erlaubt; keine personenübergreifende Generalisierung behauptet.
5. Eindeutige Laufpfade und JSON-Metriken ergänzt; TF32 deaktiviert, GPU-
   Speicherwachstum aktiviert. Original-Fit-Funktion bekommt zusätzlich einen
   Fortschrittscallback, keine Änderung des Modells oder der Verlustfunktion.

Ein echter64er-Batch von KlasseA wurde mit dem Original-CNN und Optimierer
erfolgreich auf der RTX3070Ti trainiert. `setup/model_smoke.json` dokumentiert
diesen Funktionstest, **keine Leistungsbewertung**.

## Status und Dateien

```bash
cat results/simwisense/preparation_status.json
tail -f results/simwisense/setup/preparation.log
cat results/simwisense/queue_status.json
```

Nach vollständiger Aufbereitung startet automatisch das CNN-Training.
Erst dann entstehen:

```bash
cat results/simwisense/runs/Classroom_m1_242_seed42/status.json
tail -f results/simwisense/runs/Classroom_m1_242_seed42/metrics.jsonl
```

Erwartete Ergebnisse: `best_model.h5`, `results.json`,
`test_predictions.npz`, Confusion-Matrix-CSVs und `config.json` mit
Dateihashes und Samplezahlen. Kein vorweggenommenes Reproduktionsergebnis.
Rechner muss eingeschaltet bleiben. Eine Datei `results/simwisense/STOP`
verhindert den automatischen Trainingsstart; sie beendet keinen laufenden
Download oder Trainingsprozess.

Prozesse unter `processes.json`, Queue und Training in eigener Session.
Wenn der interaktive Vorbereitungsprozess verschwindet, übernimmt die Queue
das Wiederanlaufen ab fertig gespeicherten Klassen. Explizite Fehler werden
protokolliert und nicht durch einen anderen Versuch verdeckt.

**Abgrenzung:** Dieser Versuch misst eine einzelne konkret ausgewiesene
HAR-Baseline. Erst die gemessenen Resultate zeigen, wie nahe sie am zugehörigen
Paper-Versuch liegt. Er reproduziert nicht automatisch den Gesamtmittelwert
aller drei Empfänger und Umgebungen und auch nicht das FREL-System.

## Laufkorrektur

Der erste Start brach vor der ersten abgeschlossenen Epoche mit Exitcode−6
ab: XLA fand `libdevice.10.bc` trotz vorhandener CUDA-Datei nicht.
Der Runner setzt nun explizit `XLA_FLAGS=--xla_gpu_cuda_data_dir=.../nvidia/cuda_nvcc`.
Fehlversuch unter `runs/Classroom_m1_242_seed42/failed_start_01` erhalten;
Neustart verwendet dieselben Daten, Splits und Modellparameter.
Die Queue markiert jetzt auch bei einem nativen Prozessabsturz den Laufstatus
als fehlgeschlagen, statt einen veralteten Trainingsstatus stehenzulassen.
