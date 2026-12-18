# GJWiFi E1: LTC und CfC-AutoNCP auf drei Aufteilungen

Autorisierte Erweiterung des bisherigen MLP-CfC-t04-Vergleichs: zwölf Läufe,
LTC und CfC-AutoNCP × tatsächliche/konstante Sekundenabstände × Split-Seeds
42, 43 und 44. Trainings-Seed jeweils 1. Ausschließlich Validierung;
keine Personen-LOSO-Auswertung und kein Testzugriff. Die gespeicherten
80:20-Manifeste bleiben unverändert, jede Aufnahme liegt nur in einem Split.

Encoder 90→64→32 mit GELU und Dropout 0,1, eine rekurrente Schicht mit
128 Zuständen. Die unveränderte CfC-Aggregation kombiniert letzten Zustand,
Attention-Mittelwert, Maximum und Attention-Standardabweichung, gefolgt von
Linear(512,6). Lernrate 0,0015, Adam, Batch 64, Weight Decay 0,
maximal 100 Epochen, Early Stopping nach 15 Epochen ohne Verbesserung des
Validierungsverlusts. Keine eigene Hyperparameteroptimierung für neue Modelle.

- LTC: voll verschaltete ncps-LTCCell, sechs ODE-Unterschritte, implizite
  Parameterbeschränkungen. Zeitabstände mindestens 1e-6 Sekunden für die
  numerische Integration. Gradient Checkpointing pro Paket spart Speicher;
  Vorwärtswerte und Gradienten wurden gegen dieselbe Rechnung ohne
  Checkpointing geprüft. Insgesamt 114.215 Parameter.
- CfC-AutoNCP: 128 Gesamtneuronen, 32 Motorneuronen, Sparsity-Level 0,2,
  Wiring-Seed 22222, default-Modus. Der vollständige 128-dimensionale Zustand
  wird aggregiert, nicht sechs direkte Klassenlogits wie im alten
  WISDOM-AutoNCP-Aufbau. Insgesamt 67.163 Parameter.
- Modellgrößen sind nicht angeglichen: die bisherige dichte CfC-Referenz
  besitzt 34.215 Parameter. Numerische Parameterzählung erfolgt je Lauf.
- Konstante Zeiten: Mittelwert aller positiven Abstände in den Trainingsfenstern
  des jeweiligen Splits, einschließlich der im Protokoll vorhandenen
  Fensterüberlappung. Keine Validierungsdaten zur Bestimmung der Konstante.
  Der erste Abstand jedes Fensters ist null, Padding wird ignoriert.
- Echte und konstante Variante starten innerhalb jeder Modellfamilie mit
  identischen Gewichten. Anfangsgewichte und Hash werden gespeichert.

CPU-Prüfungen: endliche Ausgaben und Gradienten, variable Sequenzlängen,
Padding-Invarianz, identische Initialisierung und Invarianz der konstanten
Variante gegenüber dem gelieferten Zeitvektor. GPU-Prüfung: vollständiger
Vorwärts-/Rückwärtsschritt mit Batch 64 und maximal 324 Paketen für beide
Modelle, siehe `gpu_preflight.json`.

Die zwölf Läufe laufen nacheinander. Bereits vorhandene GPU-Prozesse bleiben
aktiv. Bei weniger als 2.500 MiB freiem GPU-Speicher wartet die Queue vor dem
nächsten Lauf. Training fällt nicht stillschweigend auf CPU zurück.
Ein abgeschlossener Lauf wird beim erneuten Start übersprungen. Ein
unterbrochener einzelner Lauf beginnt erneut; keine Wiederaufnahme mitten
in einer Epoche. Ein Neustart des Rechners erfordert erneuten Queue-Start.

Status: `status.json`; Einzellogs: `<job>/run.log`; Ergebnisse nach jedem Lauf:
`RESULTS.md` und `comparison.json`. Mittelwerte und Stichproben-SD über
Datenaufteilungen, keine Drei-Trainings-Seed-Streuung.

Reproduktion im Projektverzeichnis mit GPU-Zugriff:

```sh
OMP_NUM_THREADS=2 .venv/bin/python -m scripts.queue_gjwifi_liquid_validation --prepare
OMP_NUM_THREADS=2 .venv/bin/python -u -m scripts.queue_gjwifi_liquid_validation
```

`protocol.json` enthält Zeitkonstanten, Split-Prüfsummen, Umgebung,
CPU-Prüfungen und Quellcode-Prüfsummen; `source_snapshot/` bewahrt die Quellen.
