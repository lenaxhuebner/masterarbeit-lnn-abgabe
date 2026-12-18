# WISDOM: Amplitudendifferenzen, Seed1

Dieser Versuch untersucht Amplitudendifferenzen nach der fensterweisen
Standardisierung. Verglichen werden LSTM und CfC mit echten beziehungsweise
konstanten Zeitabständen, jeweils mit Seed 1.

## Eingabe

Aus den ursprünglichen, bereits geclippten 50×50-Amplitudenfenstern:

`d[0,c] = 0; d[t,c] = a[t,c] - a[t-1,c]` für `t=1,...,49`.

Keine zusätzliche Standardisierung, keine Division durch Δt und kein zusätzlicher
Zeit-/Dummykanal. Das entspricht der Differenzoperation im NFS-Fi-Vergleich;
WISDOM behält50 Merkmale, damit die bisherigen Architekturen und Anfangsgewichte
exakt wiederverwendet werden können. Der Nullvektor am Anfang hält die Zahl der
Schritte bei50; er ist kein nachträgliches Padding.

Konstante kanalweise Offsets fallen weg. Multiplikative Skalierung und die
Stärke der Schwankungen bleiben erhalten. Differenzen sind daher ein anderer
Eingriff als der Z-Score. Zeitliche Änderungen können auch Empfangs-/Messartefakte
enthalten; es wird kein garantierter Nutzen genauer Zeitabstände angenommen.

Es werden keine Differenzen über Fenster- oder Aufnahmegrenzen gebildet.
Zeitstempel, Reihenfolge, Labels, Fenster-IDs und Originalsplit bleiben erhalten.
Original-Clipping bleibt als historischer Vorverarbeitungsschritt bestehen und
beruht auf dem früheren gesamten Datenbestand vor Split. Differenzen selbst
verwenden keine gelernte Statistik und keine Labels.

Separater Cache: `data/processed/wisdom/amplitude_difference_50x50/`.
12.285 Trainings-,1.365 Validierungs- und1.517 Testfenster. Labels und Provenienz
sind byteidentische Kopien. Testamplituden wurden transformiert, aber es erfolgt
keine neue Testauswertung.

## Vergleich

1. LSTM70→35, Mittelwert aller Zustände der zweiten Schicht.
2. CfC70→35, gleicher Readout, echte Abstände in Sekunden.
3. Architekturgleicher CfC, konstante Abstände aus dem Trainingsmittel;
   erster Abstand0. Beide CfCs starten exakt mit denselben Gewichten.

Die gespeicherten Seed1-Anfangsgewichte der ursprünglichen Amplitudenläufe
werden für beide Modellfamilien explizit geladen. Adam0,0003, Batch8, maximal100
Epochen, bisherige EarlyStopping-Regeln auf Validierungsverlust. Parameterzahlen
bleiben49.136 für LSTM und42.244 für CfC. Keine neue Hyperparametersuche.

Alle neuen Kennzahlen ausschließlich auf den bisherigen1.365 Validierungsfenstern.
Vorhandene Werte für ursprüngliche Amplituden und Z-Score werden separat als
Referenzen übernommen. Ein explorativer Seed; bekannte Validierung, Aufnahmen
weiterhin in mehreren Splits. Kein Signifikanz-/Generalisierungsnachweis.

## Prüfungen und Status

- [Datenprüfungen](preparation_checks.json): unabhängige Subtraktion,
  erster Vektor0, endliche Werte, kumulative Rekonstruktion mit bekanntem
  Startwert, Teleskopsumme und Offsetinvarianz. Rekonstruktionsabweichung
  maximal etwa1,1e-6 durch float32-Speicherung.
- [CPU-Vorprüfung](cpu_preflight.json): Vorwärtsrechnung, endliche Gradienten,
  passende Anfangsgewichte und bestehende CfC-Zellparität; vier Trainingsfenster,
  kein Modellfit in dieser Vorprüfung.
- Nach jedem Lauf: Vorhersagen/Metriken nachrechnen, Validierungs-IDs prüfen,
  gleiche Anfangsgewichte und keine Testvorhersagen kontrollieren.
- [Aktueller Status](status.json), [Versuchsprotokoll](protocol.json),
  [Ergebnisvergleich](RESULTS.md), [Queue-Prozess](process.json).

Queue führt die drei Läufe sequenziell aus und wartet bei Bedarf auf eine
gesunde GPU mit mindestens3072MiB freiem Speicher. Andere laufende Experimente
werden nicht beendet. Es gibt keine belastbare Laufzeitgarantie bei geteilter GPU.

## PDF

[Amplituden und Differenzen](../../../figures/wisdom/amplitude_difference/wisdom_amplitude_vs_difference.pdf):
exakt dieselben sechs Validierungsbeispiele und drei Kanäle wie bei der
Z-Score-Abbildung, unveränderte physikalische Zeitachsen. PDF15cm breit,
Computer Modern Roman12 TeX-pt, keine PNGs. Beispiel-IDs:
[plot_provenance.json](plot_provenance.json).

Reproduktion:

```bash
.venv/bin/python scripts/prepare_wisdom_differences.py
results/deepseg/setup/venv/bin/python scripts/run_wisdom_differences.py
```

Der Differenzrunner verwendet die gemeinsam geprüfte Queue aus
`scripts/run_wisdom_standardized.py`, mit getrennten Cache-/Ergebnispfaden.
Vorherige standardisierte Ergebnisse werden nicht überschrieben.
Eine Datei `STOP_AFTER_CURRENT` im Ergebnisordner stoppt zwischen Läufen.
