# Daten gelöscht / Lauf beendet

Am 19.10.2026 wurden alle heruntergeladenen DeepSeg-
Datensätze, extrahierten Trainingsdaten und Rohdatenproben gelöscht.
Die Queue und das noch laufende Zustandsmodell wurden gestoppt. Code,
Umgebung, Logs, Ergebnisse und Checkpoints bleiben erhalten. Provenienz
und Splitzuordnung liegen in `data_provenance/`; Löschumfang in
`data_deletion.json`. Die folgende Beschreibung dokumentiert den früheren Lauf.

# DeepSeg: laufender Reproduktionsversuch

Gestartet am 19.10.2026 auf RTX3070Ti. Das sind Versuche mit dem offiziellen
CNN-Code, noch keine bestätigte Reproduktion der publizierten Gesamtresultate.

## Daten und Ausgangscode

- Alle 150 offiziellen Amplituden-MATs und fünf CSV-Labeldateien heruntergeladen,
  insgesamt ca.648 MiB unter `data/raw/deepseg`. SHA256, Drive-ID und Dateigröße
  stehen in `data/raw/deepseg/amplitudes_manifest.json` (155 Einträge).
- Die Amplituden sind wie im Original bereits tiefpassgefiltert und auf jedes
  20. Rohpaket reduziert. Dieser Versuch ändert diese Eingabe nicht auf native
  Rohpakete. Eine vollständige DAT und zugehörige Zeit-/Exportprobe liegen im
  vorausgehenden Audit; nicht alle Roh-DATs wurden erneut heruntergeladen.
- Unveränderte Originalquellen: Commit
  `a0f0d115b427f328280c4df4ae7ed2b6be1bac35` unter
  `results/dataset_search/after_wimans/model_independent/DeepSeg`.
- MATLAB-Fensterextraktion und Kombinationsreihenfolge in
  `scripts/prepare_deepseg_reproduction.py` übersetzt. Klassifikation:
  200 Amplitudenschritte; Zustandsmodell: 120 Schritte der ersten Differenz.
  Kein zusätzliches Resampling und keine Augmentation.
- Originalcode-Split: Wiederholungen1–5 Training, Wiederholung6 Test. Die
  Unterteilung Base(1/2), Train(3/4/5), anschließendes Base+Train wurde in der
  Originalreihenfolge über die fünf Personen erhalten. 125/25 ganze Aufnahmen,
  kein Aufnahmeüberlapp; alle Personen kommen in beiden Mengen vor.
- Ergebnis: 1250/250 Aktivitätsfenster mit 125/25 Beispielen je Klasse;
  5000/1000 Zustandsfenster mit 1250/250 je Zustand. Fensterprüfung,
  Klassenbalance pro Person und Aufnahmeüberschneidung separat geprüft.
  Erster Klassifikationsausschnitt exakt gegen Originalarray-Indizes413–612
  (MATLAB) kontrolliert. HDF5-Loader-Rücktransformation arraygenau geprüft.
  Vollständiger Extraktionsbericht und Beispielzuordnung:
  `data/processed/deepseg/original_split`.

## Lauf und Warteschlange

1. **Läuft:** `runs/classification_original_seed10`, 1600 Epochen, Batch16,
   Adam lr0.006/beta1=0.5, EMA0.9999, zehn Klassen. Wie originale BAT.
2. **Danach automatisch:** `runs/state_original_seed10`, 1600 Epochen,
   Batch16, Adam lr0.0005/beta1=0.5, EMA0.9999. Lernrate wie Zustands-BAT.
   Vier Ausgaben wie Paper-TabelleII; **der Python-Default war auch hier zehn**.
   Diese explizite Abweichung vom fehlerverdächtigen Default ist in config.json
   dokumentiert. Keine erfundene LSTM-Implementierung als Original ausgegeben.

Beide Originalpfade wurden vorab mit echten Fenstern eine Epoche inklusive
Checkpoint erfolgreich auf der GPU geprüft (`smoke_01`, `smoke_state_01`).
Diese kleinen Proben sind keine Leistungsbewertung.

Die Warteschlange stoppt bei einem Fehler. Um nur weitere Stufen auszusetzen,
Datei `results/deepseg/STOP_AFTER_CURRENT` anlegen. Das beendet keinen aktiven
Lauf. Queue-PID und Zustand: `queue_status.json`.

Fortschritt:

```bash
cat results/deepseg/runs/classification_original_seed10/status.json
tail -f results/deepseg/runs/classification_original_seed10/metrics.jsonl
cat results/deepseg/queue_status.json
```

`train.log` enthält zusätzlich die originalen Konsolenausgaben;
`checkpoints/model-*` die Modelle. Ein separater Wrapper führt Status und
Exitcode. Die Prozesse wurden mit eigener Session gestartet und benötigen
keinen offenen IDE-Terminaltab. Rechner muss eingeschaltet bleiben.

## Kompatibilität und Aussagegrenzen

- Separate Python3.11.17-Umgebung in `setup/venv`, TensorFlow2.15.1 mit
  `compat.v1`/deaktiviertem TF2-Verhalten und tf-slim1.1.0 statt contrib.
  Keine Änderung der Projekt-venv. Versionen in `setup/requirements.lock.txt`.
  Dies ist **nicht** das originale TensorFlow1.8-Binary; keine numerische
  Gleichheit der beiden Frameworkversionen behauptet.
- `scripts/adapt_deepseg_tf1.py` erstellt separate Kopien in `compat/` und
  vollständige Diffs plus Originaldatei-Hashes. Modellschichten, WeightNorm,
  Dropout, Optimierer und Trainingsschleife werden übernommen. Zusätzliche
  Anpassungen: Tensor-None-Prüfung beim EMA-Getter, Argumentverarbeitung,
  wählbare Epochen/Ausgabepfade/Klassenzahl, GPU-Speicherwachstum, JSON-Protokoll.
- TF32 deaktiviert; FP32-Referenz. Graph-Zufallsseed bleibt wie im Original
  spät gesetzt; Seed10 kontrolliert NumPy, garantiert keine identische
  Gewichtsinitialisierung verschiedener Ausführungen.
- Originalauswertung bewusst erhalten: separate Min/Max-Normalisierung für
  Training und Test, nur vollständige Batches (1248/240 bzw.4992/992),
  bestes Testergebnis über Epochen, batchweise gemittelter F1.
  Keine separate Validierung als vorhandene Originalfunktion behauptet.
- Ein Grappler-Layoutoptimierungsfehler wird beim ersten Batch protokolliert;
  TensorFlow führt den Graphen anschließend erfolgreich aus. Beide Smoke-Tests
  und der volle CNN-Lauf haben endliche Losswerte und gespeicherte Checkpoints.
- Paper80/20 und Code1250/250 bleiben verschieden. Verwendet wird der konkrete
  veröffentlichte Code-Split; keine stillschweigende Behauptung gleicher Splits.

## Noch ausstehend für die Gesamt-Reproduktion

Die aktuelle Queue trainiert die beiden Ausgangsmodelle. Automatische
Grenzfindung auf allen Aufnahmen, Bewertung mit eingefrorenem Klassifikator
und Feedbacktraining sind **noch nicht ausgeführt oder automatisch eingeplant**.
Ein gutes Ergebnis auf manuell ausgeschnittenen Fenstern wäre deshalb noch
keine Bestätigung von Figure5/7 des Gesamtsystems. Nach den Ausgangsläufen
sind die Modellstände und die Segmentierungs-/Feedbackschnittstellen zu prüfen.
Keine Zusage, identische Paperzahlen zu erhalten, bevor dies gemessen wurde.

Hintergrund: [Daten-/Codeaudit](../dataset_search/after_wimans/model_independent/DeepSeg/AUDIT.md),
[Autorenrepository](https://github.com/ChunjingXiao/DeepSeg),
[offizieller TF1-Kompatibilitätsweg](https://www.tensorflow.org/guide/migrate/migrate_tf2).
