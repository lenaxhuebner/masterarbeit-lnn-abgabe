# WISDOM: NFS-Fi-Aufbau über drei gepaarte Trainings-Seeds

Dieser Vergleich untersucht die Seed-Abhängigkeit der drei Eingabedarstellungen.
Festgelegt sind Seeds1,2,3, alle drei Eingabedarstellungen und alle vier
Modellvarianten.12 abgeschlossene Seed1-Läufe werden unverändert übernommen;
24 neue Trainingsläufe für Seeds2/3. Insgesamt36 Modell-/Eingabe-/Seed-Kombinationen.

## Fester Vergleich

| Eingaben | Modelle je Eingabe |
|---|---|
| Ursprüngliche Amplituden mit bisherigem Clipping | GRU64, GRU98, CfC echt, CfC konstant |
| Z-Score pro Fenster/Kanal | GRU64, GRU98, CfC echt, CfC konstant |
| Benachbarte Amplitudendifferenzen, erster Vektor0 | GRU64, GRU98, CfC echt, CfC konstant |

Keine neuen Daten oder Transformationen. Identische50×50-Fenster und dieselben
12.285 Trainings-/1.365 Validierungsbeispiele. Labels, Fenster-IDs und native
Zeitstempel sind byteidentisch über die Eingaben. Es wird kein Testmodell
ausgewählt und es werden keine neuen Testvorhersagen erzeugt.

NFS-Fi-Paket-MLP50→128→64, ReLU/InstanceNorm/Dropout0,1, eine rekurrente Schicht,
Mean-Pooling, Projektion hidden→32→32 und Klassifikator32→6. CfC64 mit
Backbone128×1 und LeCun-Tanh. Parameterzahlen: GRU64 43.078, GRU98 67.422,
beide CfCs67.654. Keine weitere Modellauswahl oder Hyperparametersuche.

Seed1 bleibt in seinen bisherigen Ergebnisordnern. Neue Ergebnisse liegen unter
`seed_2/{amplitude,zscore,differences}/` und
`seed_3/{amplitude,zscore,differences}/`.

## Was wird gepaart?

- Pro Seed und Modell identische vollständige Anfangsgewichte über alle drei
  Eingaben. Die kompletten CfC-Gewichte sind zusätzlich für echte/konstante
  Zeit innerhalb jedes Seeds identisch.
- Gemeinsame MLP-/Head-Gewichte starten innerhalb eines Seeds über alle
  Modellvarianten gleich; rekurrente Gewichte und der breitenabhängige erste
  Projektionslayer unterscheiden sich zwischen Modelltypen.
- DataLoader erhält jeweils denselben Seed und dieselbe Fensterreihenfolge.
  Damit ist die zufällige Trainingsreihenfolge über Eingaben innerhalb eines
  Seeds gleich. Die Anzahl der ausgeführten Epochen kann durch EarlyStopping
  unterschiedlich sein. Die ersten Epochenreihenfolgen wurden gehasht.
- Zwischen Seeds1/2/3 unterscheiden sich Gewichte und Trainingsreihenfolge
  nachweislich. Der Datensplit variiert nicht.
- Gleicher Adam0,0003, Epsilon1e-7, Weight Decay0, Batch8, maximal100 Epochen.
  Frühes Stoppen ab Epoche6 mit Geduld10/min_delta0,0001 auf Validierungsverlust.
  Gewichte des besten überwachten Zustands werden wiederhergestellt.
- Native Sekundenabstände versus konstantes positives Trainingsmittel;
  erster Abstand0, keine zusätzliche Zeitskalierung, keine Verlustaugmentation.

Die Modellquellen werden gegen die verwendeten Seed1-Dateihashes geprüft.
Alle Trainingsparameter stimmen mit dem abgeschlossenen Referenzprotokoll
überein. Keine Übertragung von auf NFS-Fi gelernten Gewichten oder dessen
zweistufigem Quell-/Zieltraining.

## Kontrollen

[paired_preparation_checks.json](paired_preparation_checks.json): gleiche
Eingabeidentitäten, Hashes von Anfangsgewichten/Reihenfolge, identische
Initialisierung innerhalb und unterschiedliche Initialisierung zwischen Seeds.

CPU-Vorprüfung je neuer Seed-/Eingabegruppe: alle vier Modelle auf vier
Trainingsfenstern, endliche Ausgaben/Gradienten und korrekt maskiertes
Mean-Pooling. [gpu_preflight.json](gpu_preflight.json): alle24 neuen
Kombinationen auf je acht Trainingsfenstern; Backpropagation ohne
Optimiererschritt, keine Validierungs-/Testauswertung in dieser Kontrolle.

Nach jedem Modell werden gespeicherte Validierungs-IDs, Labels,
Wahrscheinlichkeiten, Accuracy und Macro-F1 geprüft. Nach jeder vollständigen
Gruppe zusätzlich Tensorvergleich der gespeicherten Anfangsgewichte mit der
Original-Amplituden-Gruppe desselben Seeds.

## Auswertung

[Gesamtstatus](status.json) · [Ergebnistabelle](RESULTS.md) ·
[Einzelwerte und Aggregationen](comparison.json) · [Protokoll](protocol.json)
· [Prozess](process.json).

Berichtet werden:

- Accuracy und Macro-F1 je Eingabe/Modell als arithmetischer Mittelwert und
  Stichprobenstandardabweichung über Seeds1–3, ddof1.
- Einzelwerte bleiben in `comparison.json` erhalten. Keine Auswahl des besten Seeds.
- Gepaarte Unterschiede `CfC echt minus CfC konstant` je Seed/Eingabe, anschließend
  Mittelwert und SD dieser Unterschiede. Positive Werte bedeuten Vorteil echter
  Zeiten. Die JSON-Ausgabe zählt zusätzlich positive Seeds.
- Noch nicht vollständige Gruppen sind ausdrücklich als n/3 markiert. Ihre
  Werte sind Zwischenstände, keine finalen Drei-Seed-Ergebnisse.

Drei Trainingsseeds auf derselben bekannten Validierung sind keine drei
unabhängigen Testpopulationen. Die Streuung beschreibt Trainingszufall, nicht
die Unsicherheit über neue Personen, Orte oder Aufnahmen. Der Originalsplit
verteilt Aufnahmefenster auf mehrere Teilmengen; das frühere globale Clipping
bleibt erhalten. Kein Signifikanz- oder Gleichwertigkeitsnachweis aus drei Seeds.

## Queue

Reihenfolge: Seed2 Original/Z-Score/Differenzen, dann Seed3 in derselben
Reihenfolge; pro Gruppe GRU64, GRU98, CfC echt, CfC konstant. Sequenzielle
GPU-Läufe, mindestens2048MiB freier Speicher, maximal25% Gesamtspeicher je Worker.
Andere Experimente werden nicht beendet.

Sperrdateien verhindern doppelte Queues. Fertige Modelle werden geprüft
wiederverwendet; unvollständige Historien nicht überschrieben.
`STOP_AFTER_CURRENT` im Hauptordner stoppt zwischen Gruppen, in einem
Gruppenordner zwischen Modellen.

```bash
data/processed/wimans/env/bin/python scripts/run_wisdom_nfsfi_multiseed.py --prepare-only
data/processed/wimans/env/bin/python scripts/run_wisdom_nfsfi_multiseed.py
```

Der gemeinsame Runner ist `scripts/run_wisdom_nfsfi_architecture.py`.
Die früheren Seed1-Ergebnisse bleiben unverändert erhalten.
