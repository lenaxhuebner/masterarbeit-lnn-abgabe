# CfC: Regularisierung und Backbone-Breite

Drei zusätzliche Vortrainingsläufe mit Seed 10, Lernrate 0,0001,
nativen Zeitabständen in Sekunden, Batchgröße 64 und jeweils genau 50 Epochen.
Splits, gemeinsamer Encoder, Hidden State 64 und Klassifikationskopf bleiben
gegenüber dem vorherigen Versuch unverändert.

Jeweils eine Änderung gegenüber `../cfc_pretraining_investigation/seconds_lr0001`:

- `weight_decay_0001`: AdamW Weight Decay 0,001 statt 0,01.
- `weight_decay_zero`: AdamW Weight Decay 0 statt 0,01.
- `backbone_64`: interne CfC-Backbone-Breite 64 statt 128, Weight Decay 0,01.

Auswahl über den kleinsten Quell-Validierungsverlust. Die Referenz mit
Weight Decay 0,01 und Backbone 128 wird wiederverwendet. Kein Fine-Tuning
und keine Ziel-Testinferenz in diesem Skript. Ein Seed und wiederverwendete
Validierungsdaten erlauben zunächst nur eine explorative Einordnung.
Die offizielle Normalisierung vor dem Split bleibt als bekannte Einschränkung erhalten.

Ausführen: `data/processed/wimans/env/bin/python -u scripts/investigate_nfsfi_cfc_regularization.py`

Fortschritt: `tail -f results/nfs_fi/cfc_regularization_investigation/investigation.log`

`status.json` protokolliert den aktuellen Lauf, `summary.json` die fertige
Auswertung. Eine Datei `STOP_AFTER_CURRENT` verhindert den Start des nächsten
Laufs, ohne den aktuellen zu unterbrechen. Vorhandene Ergebnisse werden nicht
überschrieben. Die Daten werden erneut gegen die offiziellen Hashes und die
Zeitmerkmale geprüft; jeder Modelltyp erhält vor Training einen Padding- und
Gradientencheck auf Quelldaten.
