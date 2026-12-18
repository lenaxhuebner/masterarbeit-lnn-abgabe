# NFS-Fi: eigener Lauf der öffentlichen GRU-Demo

Der Referenzversuch wurde am 27.10.2026 gestartet. Ziel ist die Ausführung der
öffentlichen Demo, **keine Reproduktion der WiAnchor-Hauptzahl90,4 %**.
Ein eindeutig zugeordnetes publiziertes Ergebnis für diese Demo ist weiterhin
nicht bestätigt. Keine neue Hyperparametersuche oder eigene LSTM-/CfC-Pipeline.

## Unverändertes Versuchsdesign

Original: https://github.com/DeepWiSe888/NFS-Fi,
Commit `17b0b8dd4109e13efe2efd9fc2f35c3f0c01881c`.
Die vier relevanten Pythonquellen werden vor Trainingsstart gegen die beim
früheren Audit gespeicherten SHA256 geprüft.

- Seed10, Zielperson/Domain1, Quellen2,3,4,5, wie `circular_list(55,5,1)`.
- Zehn Klassen, Original-GRU Hidden64/eine Schicht,84.170 Parameter.
- Fertige offizielle370er-Merkmale mit240 gepaddeten Positionen, einschließlich
  des originalen Zeit-Embeddings. Keine neue Normalisierung oder Interpolation.
- Quelldaten klassen-/domainweise90/10, wie Originalfunktion.
-50 Epochen Vortraining, AdamW0,001, Batch64.
-30 Zielbeispiele je Klasse für Fine-Tuning, alle zehn Klassen verfügbar.
- Quelldaten-Replay wie Original, maximal200 FT-Epochen.
  Eingabe-MLP lr0,003, GRU lr0,0009; Projektion und Klassifikator eingefroren.
- Originale Abbruchregel: **Ziel-Testaccuracy >90 %**. Sie bleibt für diesen
  Code-Referenzversuch erhalten und beeinflusst die Trainingsdauer.
  Deshalb keine unabhängige Testbewertung und keine saubere Validierungswahl
  behaupten. Source-only und Fine-Tuning-Ergebnisse getrennt ausgeben.

## Daten

Nur die fünf erforderlichen Dateien aus dem offiziellen `Proc_Data0-15.zip`
werden übertragen, zusammen etwa1,46GiB. Das Gesamtarchiv von6,47GB wird
nicht geladen. Ziel: `data/raw/nfs_fi/official_processed_demo`.
Hugging-Face-Datenrevision, ZIP-Einträge, CRC32, Größen und SHA256 stehen in
`dataset_revision.json`, `zip_entries.json` und `data_manifest.json`.
Vier-MiB-Teilbereiche werden mit begrenzten Retries gelesen; bereits geladene
komprimierte Bytes bleiben bei Fehlern erhalten und werden beim Neustart
fortgesetzt. Eine fertige Datei wird nur nach CRC-/Größenprüfung übernommen.
Mindestens1GiB Speicherreserve wird vor jeder Domain geprüft.

Dies sind die originalen verarbeiteten MATs, keine Rekonstruktion aus unserem
abweichenden `ratio_features`-Cache. Die im Audit dokumentierten Grenzen
der offiziellen Vorverarbeitung (Domain-Normalisierung vor dem Split,
Zeit-Embedding vor Auswahl bei langen Sequenzen) bleiben damit bestehen.
Zum Demo-Referenzversuch gehört dieses Verhalten; eine bereinigte eigene
Evaluation wäre ein gesonderter Folgeversuch.

## Ausführung und minimale Anpassungen

`scripts/run_nfsfi_official_demo.py` führt die Original-Trainingsschleife aus.
Nur GPU-ID1→0, Eingabepfad und Ausgabepfad werden in einer separaten Kopie
geändert; `hardware_paths.patch` dokumentiert den Diff. Originalquellen
bleiben unverändert. Beobachter schreiben Metriken und Splitzuordnung,
ohne Zufallszahlen zu ziehen oder Trainingsdaten zu verändern.

Vorhandene isolierte Python3.9-/PyTorch2.0.1-Umgebung unter
`data/processed/wimans/env` wird wiederverwendet. h5py3.8 und Matplotlib3.7.5
werden als fehlende Imports ergänzt, NumPy1.21.5 mit kompatiblem contourpy1.0.7
beibehalten. Kein vollständiger Nachbau der Autorenumgebung (Python3.8.16,
CUDA12.2); konkrete Laufzeitversionen stehen nach Start in `config.json`.
Keine Grafiken werden automatisch erzeugt; wenn später gewünscht nur PDF.

Für diesen Lauf wurde **gleichzeitiges Training mit EHUNAM** aktiviert.
Beim Prüfen waren ca.6,6GiB GPU-Speicher und23GiB RAM verfügbar. Die neue
Queue übernimmt den bereits laufenden Download ohne Neustart und startet
anschließend bei mindestens3GiB freiem GPU-Speicher. PyTorchs GPU-Allocator
des Demo-Laufs ist auf40 % des gesamten GPU-Speichers begrenzt; CPU-Threads4.
Dies ist keine systemweite Reservierung und garantiert keine Laufzeit.
Bestehende EHUNAM-Prozesse werden nicht beendet. Beide Trainings teilen sich
Rechenleistung; Laufzeiten sind nicht als isolierte Geschwindigkeitsmessung
vergleichbar. Gewichtungen, Batchgröße und Trainingsregeln bleiben gleich.
`process_before_concurrent.json` dokumentiert die vorherige wartende Queue.

```bash
cat results/nfs_fi/official_demo/queue_status.json
tail -f results/nfs_fi/official_demo/download.log
tail -f results/nfs_fi/official_demo/train.log
```

Queue: `scripts/queue_nfsfi_official_demo.py`; Download:
`scripts/download_nfsfi_official_demo.py`. Prozess-ID unter `process.json`.
Eine Datei `STOP` in diesem Ordner verhindert den Start nach dem Download;
sie beendet kein aktives Training und keinen laufenden Download.

Nach Erfolg: `metrics.json` mit finaler Source-/Target-Accuracy vor/nach FT,
Macro-F1 und Konfusionsmatrizen; `metrics.jsonl`/`history.json` mit Verlauf,
`*_sample_ids.json` und `split_manifest.json` für die Datenzuordnung.
Die abschließenden Kennzahlen werden aus den Original-MAT-Vorhersagen
unabhängig neu berechnet. Modelle unter `run_seed10/Result_PTFT_totalD5_D1`.
Kein Ergebnis wird vor dem echten Abschluss als erfolgreich ausgegeben.

## Beschreibende Abbildungen

`scripts/visualize_nfsfi_demo.py` erzeugt ohne Training zwei getrennte PDFs:

- `figures/nfs_fi/official_demo_packet_arrivals.pdf`: 51 Paketstriche des
  ursprünglichen Beispiels, KIT-Blau `#4664AA`, ohne Diagramm- und Gesamttitel.
- `figures/nfs_fi/official_demo_sequence_statistics.pdf`: Histogramme für
  Sequenzlängen und Paketabstände der 6.610 Sequenzen aus Domänen 1–5.
  Beide Histogramme sind KIT-Blau `#4664AA`; nur die Teilüberschriften
  „Sequenzlängen“ und „Paketabstände“ bleiben erhalten.

Zeitangaben und Sample-Auswahl stammen aus den vorhandenen Demo- und
Zeitcaches. Die Abbildungen ändern weder Daten noch Modellresultate.

```sh
.venv/bin/python scripts/visualize_nfsfi_demo.py
```
