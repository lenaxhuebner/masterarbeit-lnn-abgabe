# Native CfC: Warteschlange für zehn Seeds

Die Queue wartet auf den vollständigen nativen LSTM-Lauf. Danach folgen
CfC-Seeds 39–48 mit je 200 Epochen. Kein paralleles GPU-Training.

Gleicher Split, native Pakete, Batchgröße 16, Normalisierung gültiger Pakete,
512 Zustände, Linear54, Adam 0,001, BCE pos_weight6, Schwelle0,5.
CfC erhält zusätzlich die gemessenen Paketabstände in Millisekunden,
einschließlich dt=0 für den ersten Punkt. CfCCell default/lecun_tanh,
Backbone128/eine Schicht, nur die Zelle wird kompiliert.
Test-basierte Modellauswahl bleibt erhalten; kein unabhängiges Validierungsset.

```bash
# Die bereits gestartete Warteschlange beobachten
cat results/wimans/native_cfc/status.json
tail -f results/wimans/native_cfc/train.log

# CfC nach dem aktuell laufenden Seed beenden (oder vor Start abwählen)
touch results/wimans/native_cfc/STOP_AFTER_SEED
```

`STOP_AFTER_SEED` beendet den gerade laufenden Seed vollständig und startet
keinen weiteren. Ein CfC-Seed dauert laut Benchmark ungefähr 16 Stunden.
Für einen sofortigen Abbruch kann der Prozess beendet werden; dann ist der
aktuelle Seed unvollständig. Beste Gewichte bleiben erhalten, aber es gibt
keinen vollständigen Optimizer-/RNG-Checkpoint zur Fortsetzung dieses Seeds.

Nach jedem Seed werden `partial_result.json` und `comparison.json`
aktualisiert. Verglichen werden nur identische abgeschlossene Seeds beider
Modelle; `result.json` entsteht erst nach zehn Seeds. Ein früher Stopp wird
explizit als unvollständige Serie markiert. Vorherige fertige Seeds bleiben
erhalten und können beim erneuten Start übersprungen werden.

Fortsetzen nach einem geordneten Stopp:

```bash
rm results/wimans/native_cfc/STOP_AFTER_SEED
.venv/bin/python -u scripts/run_wimans_native_cfc_queue.py
```

Der bestehende LSTM-Prozess läuft weiterhin mit zehn Seeds. Ein vorzeitiges
Beenden dieses Prozesses beendet die Queue-Abhängigkeit nicht automatisch
erfolgreich: Bei einem unerwarteten Abbruch wartet CfC nicht blind weiter,
sondern meldet einen Fehler. Ein geordneter früher LSTM-Abschluss muss als
solcher dokumentiert werden.
