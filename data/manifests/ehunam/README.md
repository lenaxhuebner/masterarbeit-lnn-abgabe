# EHUNAM-Manifeste

Die Datenvorbereitung besteht aus einem neutralen Aufnahme- und Fensterindex.
Eine Splitzuordnung wird erst danach durch das gemeinsame
Subject-Holdout-/LOSO-Protokoll hinzugefuegt.

## 1. Aufnahmeindex

```bash
PYTHONPATH=. .venv/bin/python -m src.data.ehunam.manifest
```

`har_recordings.csv` enthaelt Metadaten aller Aufnahmen.
`har_irregular_single_label_sets_05_06.csv` beschraenkt den Versuch auf die
unregelmaessig abgetasteten Aufnahmen aus den Sets 05 und 06 sowie die sechs
Aktivitaeten `W`, `S`, `J`, `T`, `G` und `F`.

Die `recording_group_id` identifiziert eine physische Aufnahme ueber alle
Receiver hinweg. Sie ist die kleinste Einheit, die einem Split zugeordnet
werden darf.

## 2. Neutraler Fensterindex

```bash
PYTHONPATH=. .venv/bin/python -m src.data.ehunam.windowing
```

Der Fensterindex
`har_irregular_single_label_sets_05_06_windows_1s.csv` enthaelt
standardmaessig nicht ueberlappende Ein-Sekunden-Fenster. Die Grenzen werden in
realer Zeit bestimmt, weshalb die Fenster unterschiedlich viele Frames
enthalten duerfen. Der Index besitzt bewusst noch keine Splitzuordnung.

## 3. Subject-Holdout- und LOSO-Folds

```bash
PYTHONPATH=. .venv/bin/python -m src.data.ehunam.loso
```

Das Skript erzeugt `loso/fold_test_a.csv` bis
`loso/fold_test_g.csv`. In jedem Fold gilt:

- Die im Dateinamen genannte Person bildet vollstaendig den Testsplit.
- Rund 20 Prozent der Aufnahmegruppen der anderen Personen bilden Validierung.
- Die restlichen rund 80 Prozent bilden Training.
- Die Validierungsauswahl ist mit Seed 42 reproduzierbar und nach Aktivitaet
  annaehend ausgeglichen.
- Alle Fenster und Receiver einer `recording_group_id` bleiben im selben
  Split.

Ein einzelner Fold wird fuer schnelle Modellversuche verwendet. Alle sieben
Folds zusammen bilden die vollstaendige LOSO-Auswertung.

## 4. Fold-spezifische Normalisierung

```bash
PYTHONPATH=. .venv/bin/python -m src.data.ehunam.normalization --loso
```

Fuer jeden Fold werden eigene Standardisierungswerte ausschliesslich aus dessen
Trainingssplit berechnet. Die Dateien liegen unter
`data/processed/ehunam/normalization/loso/` und werden anhand des
Fold-Manifests automatisch ausgewaehlt.
