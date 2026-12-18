# Untersuchung des schwachen CfC-Vortrainings

Erste Diagnose auf20 klassenbalancierten Quellvalidierungssamples:
Padding- und Einzel-/Batchverarbeitungskontrollen bestehen für beide Modelle.
Beim ausgewählten GRU-Vortrainingscheckpoint liegen im Mittel24,83 % der
absoluten Eingabegradientenmasse auf den letzten zehn Paketen, beim CfC99,95 %.
Das ist ein Hinweis auf eine sehr starke lokale Konzentration am Sequenzende
in diesem CfC, kein alleiniger Nachweis seiner globalen Erinnerungslänge.
Die CfC-Gates liegen bei13,49 % der untersuchten gültigen Neuronen/Schritte
unter0,01 oder über0,99. Der mittlere Betrag des zeitabhängigen Gate-Terms
beträgt0,0485 gegenüber2,6005 für den zeitunabhängigen Offset. Das motiviert
die geplanten Skalierungs- und Lernratenkontrollen, beweist noch keine Ursache.
Die technische GRU-Gradientendiagnose verwendet den nativen, differenzierbaren
GRU-Pfad ohne cuDNN; Training und vollständige Validierung bleiben unverändert.

Ausgangspunkt der Untersuchung:
GRU bestes Quellvalidierungsergebnis97,97 %, CfC57,46 %.
Beide verwendeten denselben Split, MLP und Ausgabekopf, Hidden64,
AdamW0,001,50 Vortrainingsepochen. Das CfC lernt bereits die Quelldaten
deutlich schlechter; die Diagnose setzt deshalb vor dem Fine-Tuning an.

## Technische Prüfung

Originale370 Merkmale bleiben unverändert. Paketzuordnung und separate
float32-Cachezeiten werden nochmals gegen alle offiziellen Zeit-Embedding-
Merkmale geprüft. Statistik und Skalierung werden ausschließlich aus den
positiven gültigen Abständen der4.710 Quelltrainingssamples berechnet.

An einem festen, klassenbalancierten Ausschnitt von20 der543
Quellvalidierungssamples werden GRU und CfC mit initialen sowie ausgewählten
Vortrainingsgewichten geprüft:

- Wiederhergestellte Validierung reproduziert die gespeicherten Werte.
- Änderung ausschließlich gepaddeter Eingaben darf die Ausgabe nicht ändern.
- Einzelverarbeitung gültiger Sequenzen muss der Batchverarbeitung entsprechen.
- Gradienten an echten Paketen und Zeiteingaben sind endlich; Paddinggradienten0.
- Lokale Gradientenmasse am Sequenzende, Gradienten je Modul und CfC-Zeitgates
  werden protokolliert. Inputgradienten sind lokale Sensitivität, kein
  eigenständiger Nachweis einer bestimmten Erinnerungslänge.

## Begrenzter Vortrainingsvergleich

| Bedingung | Lernrate | Zell-Zeitangabe | Epochen |
|---|---:|---|---:|
| Bestehende Referenz | 0,001 | Echte Sekunden |50, vorhandener Lauf |
| Neue Kontrolle1 | 0,0003 | Echte Sekunden |50 |
| Neue Kontrolle2 | 0,0001 | Echte Sekunden |50 |
| Neue Kontrolle3 | 0,0003 | Echte Sekunden / mittlerer Trainingsabstand |50 |
| Neue Kontrolle4 | 0,0003 | Konstant1 für jeden gültigen Folgeschritt |50 |

Erster Abstand und Padding sind stets0. Die16 ursprünglichen Zeitmerkmale
bleiben auch bei konstanten Zellzeiten vorhanden. Diese Kontrolle entfernt
also nicht sämtliche Zeitinformation aus dem Modell. Keine Signal-
Standardisierung, Filterung, Interpolation oder Änderung der Sequenzauslese.
Gleiche initiale CfC-Gewichte, Seed10, dieselbe Batchreihenfolge,
Batch64 und AdamW WeightDecay0,01. Kein Gradient-Clipping. Gradientennormen
werden pro Batch erfasst, um instabile Updates zu erkennen.

Alle neuen Varianten verwenden4.710 Quelltrainings- und543
Quellvalidierungssamples. Keine Zielpersonen-Inferenz, kein Fine-Tuning,
keine erneute Testauswertung. Die gemeinsame Dateiladefunktion liest auch die
Zieldomain aus den vorhandenen Dateien und prüft ihre Datenintegrität;
Zielbeispiele werden keinem Diagnose-/Trainings-/Inferenzloader übergeben.
Checkpointwahl und Rangfolge ausschließlich nach Quellvalidierungsverlust.
Ein einzelner Seed und eine bekannte Validierungsmenge: explorative
Optimierungsdiagnose, keine abschließende Leistungsbewertung.

## Status

```bash
cat results/nfs_fi/cfc_pretraining_investigation/status.json
tail -f results/nfs_fi/cfc_pretraining_investigation/investigation.log
```

Skript: `scripts/investigate_nfsfi_cfc.py`. Eigene Session, GPU parallel
zu EHUNAM mit40 % Allocatorlimit und vier CPU-Threads.
`STOP_AFTER_CURRENT` im Ergebnisordner verhindert den nächsten Kontrolllauf.
Fehler stoppen die Untersuchung und werden im Status ausgewiesen.

Nach Diagnose: `baseline_diagnostics.json` und `time_statistics.json`.
Pro Kontrolllauf `metrics.jsonl`, `best.pt`, `result.json`.
Am Ende `summary.json` mit Referenz, Ergebnissen und bester Bedingung nach
vorab festgelegtem Validierungsverlust. Originalmodelle bleiben unverändert.
Keine zusätzlichen Grafiken; falls später angefordert ausschließlich PDFs.
