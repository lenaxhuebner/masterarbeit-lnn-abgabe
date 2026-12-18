# WISDOM: gleicher NFS-Fi-Aufbau auf drei Amplitudendarstellungen

Der übertragene NFS-Fi-Modellaufbau wird zusätzlich mit ursprünglichen
und normalisierten Amplituden untersucht. Acht neue Läufe, Seed1. Die vier bereits
abgeschlossenen Differenzläufe werden als Referenz wiederverwendet.

## Eingaben

| Bezeichnung | Vorverarbeitung | Cache |
|---|---|---|
| Original-Amplitude | Bisheriges Original-Clipping; kein zusätzlicher Z-Score oder Differenzieren | `original_code_50x50` |
| Fenster-Z-Score | Mittelwert0 und Populations-SD1 je eigenem Fenster/Kanal, epsilon1e-8; konstante Kanäle0 | `window_zscore_50x50` |
| Differenzen, vorhandene Referenz | Benachbarte Original-Amplituden subtrahieren, erster Vektor0, keine Zeitdivision | `amplitude_difference_50x50` |

Alle Caches liegen unter `data/processed/wisdom/` und enthalten dieselben
50×50-Fenster. Original-Amplitude bezeichnet keine unbearbeiteten komplexen CSI:
Das bisherige Clipping bleibt erhalten. Dessen globale Perzentilbestimmung vor
Split bleibt eine Einschränkung. Z-Score-Statistiken stammen dagegen allein
aus dem jeweiligen vollständigen Fenster, nicht aus anderen Beispielen.

## Modelle und unveränderte Kontrollen

Je neuer Eingabe dieselben vier Modelle wie im abgeschlossenen Differenzversuch:

| Modell | Parameter | Zeitinput |
|---|---:|---|
| GRU64 | 43.078 | keiner |
| GRU98 | 67.422 | keiner |
| CfC64 echt | 67.654 | native Abstände in Sekunden |
| CfC64 konstant | 67.654 | mittlerer Trainingsabstand, erster Abstand0 |

Paket-MLP50→128→64 mit ReLU/InstanceNorm/Dropout0,1; eine rekurrente Schicht;
Mean-Pooling; Projektion hidden→32→32 und Klassifikator32→6. Der CfC verwendet
Backbone128×1 und LeCun-Tanh. Die InstanceNorm-Aufrufe und das übrige Quellmodell
bleiben unverändert. Die Modellspezifikation steht im
[Referenzbericht](../nfsfi_architecture_difference_seed1/README.md).

Die komplette Anfangsinitialisierung ist für jedes Modell über alle drei
Eingabedarstellungen exakt gleich. Architektur, Optimierer, Lernrate und
Zeitübergabe werden ebenfalls exakt mit dem abgeschlossenen Differenzprotokoll
verglichen. Zwischen den beiden CfCs sind zusätzlich die gesamten Gewichte
identisch. Die gemeinsamen MLP-/Head-Gewichte sind über alle Modelle gleich;
die GRU98 hat aufgrund ihrer Breite einen angepassten ersten Projektionslayer.

- Seed1, Adam0,0003, Epsilon1e-7, kein Weight Decay, Batch8.
- Maximal100 Epochen, EarlyStopping auf Validierungsverlust ab Epoche6,
  Geduld10 und min_delta0,0001, Wiederherstellung des besten Zustands.
- Unverändert12.285 Trainings-/1.365 Validierungsfenster.
- Keine künstlichen Verluste, keine neue Parametersuche, kein NFS-Fi-Vortraining.
- Neue Modellvorhersagen ausschließlich auf Validierung, kein Testzugriff für
  Metriken oder Modellwahl.

## Prüfungen

[paired_input_checks.json](paired_input_checks.json) prüft vor Training:

- Byteidentische Train-/Val-Labels und Zeit-/Fensterprovenienz zwischen allen
  Eingaben und der Differenzreferenz.
- Exakte Anfangsgewichts-Hashes und identische Parameterzahlen aller vier Modelle.
- Gleiche Architektur, Optimierer-/EarlyStopping-Konfiguration und Zeitparameter.

Die jeweiligen Vorprüfungen in den beiden Ergebnisordnern prüfen endliche
CPU-Ausgaben/-Gradienten und maskiertes Mean-Pooling. Die
[GPU-Vorprüfung](gpu_preflight.json) prüft alle acht Kombinationen mit je acht
Trainingsfenstern, ohne Optimiererschritt oder Validierungsauswertung.

Nach jedem Lauf: Vorhersagen/Metriken nachrechnen und Validierungs-IDs prüfen.
Nach jeder vollständigen Eingabegruppe: gespeicherte Initialgewichte noch einmal
Tensor für Tensor gegen die Differenzreferenz vergleichen.

## Status und Ergebnisse

[Gesamtstatus](status.json) · [Ergebnistabelle](RESULTS.md) ·
[Protokoll](protocol.json) · [Prozess](process.json).

Erst Original-Amplitude (vier Modelle), danach Fenster-Z-Score (vier Modelle),
sequenziell. Detailstatus und Trainingshistorien:

- `results/wisdom/nfsfi_architecture_amplitude_seed1/`.
- `results/wisdom/nfsfi_architecture_zscore_seed1/`.

Die gemeinsame Ergebnistabelle enthält auch die vier abgeschlossenen
Differenzreferenzen. Fehlende neue Zeilen sind nicht fertig, keine Nullwerte.
Die Queue wartet bei Bedarf auf mindestens2048MiB freien GPU-Speicher;
pro Modellprozess maximal25% Gesamtspeicher. Andere Experimente werden nicht beendet.

Ein explorativer Seed, bekannte Validierung und weiterhin Aufnahmeausschnitte
in mehreren Splits. Keine Signifikanz- oder Generalisierungsbehauptung. Durch
gleiche Architektur und Initialisierung ist dieser Repräsentationsvergleich
enger kontrolliert als der vorherige Vergleich alter/neuer Modellaufbauten.

Reproduktion:

```bash
data/processed/wimans/env/bin/python scripts/run_wisdom_nfsfi_input_comparison.py --prepare-only
data/processed/wimans/env/bin/python scripts/run_wisdom_nfsfi_input_comparison.py
```

Sperrdateien verhindern doppelte Queues. Fertige Läufe werden geprüft übernommen,
unvollständige Trainingshistorien nicht überschrieben. `STOP_AFTER_CURRENT` im
Gesamtordner stoppt zwischen Eingabegruppen; im jeweiligen Detailordner zwischen
einzelnen Modellen.
