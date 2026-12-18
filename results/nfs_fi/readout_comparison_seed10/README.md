# NFS-Fi: letzter Zustand versus Mean Pooling

Seed 10; identische vorhandene Splits; genau 50 Vortrainings- und 200
Fine-Tuning-Epochen. Checkpoint-Auswahl ausschließlich über den jeweiligen
Validierungsverlust. Das bereits vorhandene GRU-Ergebnis mit letztem Zustand
unter `../validation_gru_cfc_seed10/gru` wird als Referenz wiederverwendet.

Neue Läufe in Reihenfolge:

1. `gru_mean`: GRU mit Mean Pooling, PT-Lernrate 0,001, Weight Decay 0,01.
2. `cfc_last`: CfC mit letztem Zustand, PT-Lernrate 0,0001, Weight Decay 0,001.
3. `cfc_mean`: CfC mit Mean Pooling, dieselben CfC-Hyperparameter.

Mean Pooling mittelt die rekurrenten Zustände aller gültigen Pakete einer
Sequenz. Padding trägt weder zum Zähler noch zum Nenner bei. Keine zusätzlichen
trainierbaren Parameter; alle Pakete werden weiterhin einzeln rekurrent
verarbeitet. CfC erhält native Zeitabstände in Sekunden; beide Modelle behalten
die offiziellen Zeitmerkmale im Eingang. Hidden State 64, CfC-Backbone 128.

Das Fine-Tuning übernimmt unverändert MLP-Lernrate 0,003, rekurrente Lernrate
0,0009, Weight Decay 0,001 und Quell-Replay mit 600 Beispielen; Projektion und
Klassifikator werden eingefroren. Diese FT-Einstellungen werden hier nicht
zusätzlich optimiert. Für das CfC-Readout-Paar sind somit alle Einstellungen
bis auf das Readout identisch.

`readout_preflight.json` protokolliert die erfolgreichen Checks: explizites
maskiertes Mittel, Padding-Invarianz, Einzel- versus Batchauswertung,
Übereinstimmung mit Last-State bei Sequenzlänge eins, endliche Gradienten an
allen gültigen Schritten und unveränderte Parameterzahlen. Die Originaldaten
werden vor jedem Lauf erneut gegen die Hashes geprüft.

Fortschritt:

```bash
cat results/nfs_fi/readout_comparison_seed10/queue_status.json
tail -f results/nfs_fi/readout_comparison_seed10/gru_mean.log
```

Für CfC entsprechend `cfc_last.log` bzw. `cfc_mean.log` verwenden. Eine Datei
`STOP_AFTER_CURRENT` verhindert weitere Starts nach dem aktuellen Lauf.
Vorhandene Ergebnisse werden nicht überschrieben.

Grenzen: ein Seed, explorativ bereits betrachteter Ziel-Testsplit,
offizielle Domain-Normalisierung vor dem Split beibehalten. CfC hatte mehr
Vorversuche zur Hyperparameterwahl; die Ergebnisse belegen primär den
Readout-Effekt innerhalb einer Architektur, keine abschließende Rangfolge.
