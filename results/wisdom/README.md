# WISDOM

WISDOM wurde für den Modellvergleich ausgewählt, weil der Datensatz echte
Paketzeitstempel enthält. Weitere Auswahlkriterien sind
unregelmäßige Empfangsabstände und eine öffentlich verfügbare LSTM-Referenz.

## Festgelegter Ausgangspunkt

- Originalcode: https://github.com/senselab-iitm/wisdom
- Fixierter Commit: `577ca900e4048d7a0b914d763049841d546d9484`.
- Ausgangsmodell: unkomprimiertes `har_rnn_70_35`,
  BatchNorm → LSTM(70, return_sequences=True) → LSTM(35) → Dense(6, softmax),
  rechnerisch 49.136 Parameter insgesamt (49.036 trainierbar).
- Eingabe der öffentlichen Code-/Artefaktreferenz: 50 Pakete × 50
  Unterträgeramplituden; keine zeitliche Interpolation ergänzen.
- Sechs Klassen: empty, standing, sitting, sittingupdown, jumping, walking.
- Originalauswahl: 18 Dateien aus Lab, Corridor und Parking.
- Originalsplit: zufällige Fensteraufteilung, ungefähr 81/9/10 Train/Val/Test.

Verifizierte Zuordnung, vollständiges Trainingsprotokoll und Dateiliste:
[Paper-/Code-/Datenzuordnung](../dataset_search/after_wimans/round3/WISDOM/assignment_20261021/README.md).
Die [Zeitprobe](../dataset_search/after_wimans/round3/WISDOM/time_probe_20261021/README.md)
bestätigt Paketzeiten an zwei begrenzten Rohdatenausschnitten.

## Vorgehen für die Versuche

Zuerst die öffentliche LSTM-Code-/Artefaktreferenz nachvollziehen. Dabei
Originalaufteilung und Vorverarbeitung dokumentieren und tatsächliche
Fenster-IDs speichern. Die gemessenen Resultate als eigene Reproduktion
ausweisen; eine exakte Zuordnung zu den Paperwerten ist noch nicht gesichert.

Für den anschließenden eigenen LSTM-/CfC-/LTC-Vergleich die ursprünglichen
Zeitwerte mit derselben Gültigkeitsmaske und denselben Paketindizes wie die
CSI-Werte erhalten. Modelle mit denselben Daten, Splits und vergleichbaren
Budgets vergleichen. Änderungen am Split oder an der Vorverarbeitung als
eigenes Protokoll dokumentieren.

## Aussagegrenzen und Stand

Die Papers nennen fünf Personen und vier Orte sowie 100 × 48 Eingaben.
Die geprüften öffentlichen Modelle verwenden 50 × 50. Personen- und
Wiederholungslabels sind dem öffentlichen Dateibestand nicht verlässlich
zugeordnet; deshalb kein striktes LOSO behaupten. Der Originalsplit kann
Fenster derselben Aufnahme auf mehrere Teilmengen verteilen.

Alle 26 öffentlich inventarisierten HAR-Rohdateien und die beiden originalen
Beschreibungsdateien wurden nach `data/raw/wisdom/human_activity_recognition`
heruntergeladen. Gesamtgröße: 474.441.992 Byte (rund 452 MiB). Die originale
Ordnerstruktur `indoors/{lab,corridor}` und `outdoors/{parking,yard}` bleibt
erhalten. Alle 18 im Original-RNN-Code referenzierten Dateien sind enthalten.

Downloadquellen und Dateizuordnung stehen im
[Dateninventar](../dataset_search/after_wimans/round3/WISDOM/assignment_20261021/data_assignment.json).
Das Downloadskript schreibt Dateigrößen, URLs und SHA256-Prüfsummen nach
`data/raw/wisdom/download_manifest.json`; diese Datei entsteht beim Download.
Alle 28 Dateien wurden nach dem Download erneut auf Größe und SHA256 geprüft:
[Prüfbericht](download_verification.json). Das ist eine Downloadprüfung,
kein vollständiger CSI-/Zeitqualitätsaudit.

Die beiden Dateien `lab_walking_fast_…` und `parking_walking_fast_…` sind
jeweils byteidentisch zur entsprechenden `walking`-Datei. Jeweils zwei
Originalpfade teilen sich per Hardlink eine Datei. In beiden Fällen handelt
es sich um dieselbe Aufnahme. Der Original-RNN-Code verwendet ausschließlich
die Pfade ohne den Zusatz `fast`. Ein erneuter Download ersetzt den jeweils
betroffenen Pfad erst nach der Prüfung der Downloadlänge.

Download erneut ausführen; bestehende Dateien werden gegen das Manifest geprüft:

```bash
python3 scripts/download_wisdom.py
```

## Original-LSTM-Versuch abgeschlossen

`har_rnn_70_35` wurde nach der öffentlichen Code-/Artefakt-
Pipeline trainiert: [Laufverzeichnis](runs/har_rnn_70_35_original_seed1).
Der Code gehört zum Workshop-Paper 2024 und dessen Artefaktpaper. Beide
Papers einschließlich Journalfassung beschreiben andere Eingabedimensionen;
dieser Lauf folgt der tatsächlich veröffentlichten 50 × 50-Implementierung.

- Originaler Loader, Unterträgerauswahl, Clipping und Split unverändert genutzt.
- 15.167 Fenster: 12.285 Training, 1.365 Validierung, 1.517 Test.
- Alle Rohdatei-Prüfsummen sowie das erste Fenster jeder der 18 Dateien gegen
  die gespeicherten Splitarrays exakt geprüft. Fenster-IDs sind disjunkt;
  Aufnahmen sind wie im Original über die Teilmengen verteilt.
- Präparation und Zeit-/Fensterzuordnung:
  `data/processed/wisdom/original_code_50x50/manifest.json` und
  `*_provenance.npz`. Originalzeiten bleiben parallel erhalten, ohne dem
  Originalmodell als Eingabe hinzugefügt zu werden.
- Originalarchitektur und Original-EarlyStopping direkt aus dem Autorencode
  importiert; Batch8, Adam-Defaults, maximal 100 Epochen.
- Expliziter Seed1 für Initialisierung und Training; Originalskript setzt
  keinen entsprechenden Seed. Split weiterhin wie im Original random_state1.
- Vorhandene Umgebung `results/deepseg/setup/venv`, TensorFlow2.15.1,
  Keras2.15.0, RTX3070Ti. Autorenmodellmetadaten nennen Keras2.13.1.
  Umgebung unverändert weiterverwendet, Paketversionen im Lauf gespeichert.
- TensorFlow-GPU-Speicher wächst nach Bedarf; TF32 ist deaktiviert.
- Testauswertung einmal nach Abschluss; keine Auswahl anhand von Testwerten.

Implementierung: [run_wisdom_original.py](../../scripts/run_wisdom_original.py).
`status.json` zeigt den aktuellen Zustand, `history.csv` die Epochenwerte.
Bei erfolgreichem Abschluss enthält `metrics.json` Accuracy, Macro-F1 und
Konfusionsmatrix; `har_rnn_70_35/` enthält das gespeicherte Modell.

### Ergebnis des ersten Laufs (Seed1)

| Kennzahl | Ergebnis |
|---|---:|
| Test-Accuracy | 94,0013 % |
| Test-Macro-F1 | 93,9335 % |
| Test-Loss | 0,19815 |
| Testfenster | 1.517 |
| Ausgeführte Epochen | 38 |
| Wiederhergestellte Epoche | 28 |
| Trainingsdauer einschließlich Endauswertung | 152,88 s |

EarlyStopping wählte die Gewichte ausschließlich anhand des Validierungsverlusts.
Die wiederhergestellten Gewichte wurden gegen den vom Callback gespeicherten
Bestzustand geprüft. Gespeicherte Testvorhersagen wurden unabhängig erneut in
Accuracy, Macro-F1 und Konfusionsmatrix umgerechnet; alle Werte stimmen überein.

[Kennzahlen](runs/har_rnn_70_35_original_seed1/metrics.json),
[Klassenmetriken](runs/har_rnn_70_35_original_seed1/test_per_class_metrics.csv),
[Konfusionsmatrix](runs/har_rnn_70_35_original_seed1/test_confusion_counts.csv),
[Prüfprotokoll](runs/har_rnn_70_35_original_seed1/verification.json).

Dies ist ein einzelner eigener Code-Reproduktionslauf mit zufälligem
Fenstersplit, kein LOSO-Ergebnis und kein Mehr-Seed-Mittelwert. Die
Paper-/Code-Eingabedifferenz und Laufzeitversionsabweichung bleiben bestehen.

[Vergleich mit dem Paper](paper_comparison.md): Abbildung5 zeigt am
RNN-Punkt mit ungefähr50K Parametern visuell rund94% Accuracy, passend zu
unseren94,00%. Die Textangabe „ungefähr95%“ ist eine gerundete Beschreibung
des Plateaus größerer LSTMs und kein exakt zugeordnetes Modellergebnis.

## Zusätzlicher Versuch mit Paper-Eingabeform

Ein zweiter Lauf wurde mit **100 Paketen × 48
Datenunterträgern** abgeschlossen. Modellgröße70→35 und übrige
Trainingsparameter entsprechen dem ersten Lauf. Die48er-Auswahl ist anhand
des Nullmusters der Rohdaten und der üblichen vier Pilotpositionen abgeleitet;
die genaue Autorenindexliste ist nicht bekannt.
[Protokoll und Prüfungen](paper_shape_100x48.md),
[Laufverzeichnis](runs/har_rnn_70_35_paper100x48_seed1).

Ergebnis Seed1: **95,12% Test-Accuracy**, **95,24% Macro-F1** auf758
Testfenstern. EarlyStopping nach79 Epochen, Gewichte aus Epoche69, Dauer
248,17s. Gegenüber50×50 beträgt der deskriptive Accuracy-Unterschied
+1,12Prozentpunkte. Die Testfenster unterscheiden sich; beide Eingabedimensionen
wurden gemeinsam verändert. Vorhersagen und Kennzahlen sind unabhängig geprüft.

## Zeitstempel und Empfangslücken

Der [Zeitstempelaudit aller 18 verwendeten Rohaufnahmen](timestamp_audit/README.md)
bestätigt unregelmäßige lokale Paketzeiten in µs: Median Δt 2,396 ms,
Mittel 6,834 ms, Maximum 355,294 ms; keine doppelten/rückwärtslaufenden Werte.
12,77 % der 100er-Fenster enthalten eine Lücke über 100 ms. Eine Funkverlustquote
ist ohne Sender-Sequenznummern oder verifiziertes Sendeschema nicht bestimmbar.

## CfC-Vergleich

Der [Ersatz der LSTM-Schichten durch CfC](cfc_comparison.md) wurde geprüft:
Zustandsgrößen70→35, dieselben100 × 48-Fenster und dieselben Splits,
zusätzlich echte Paketabstände in Sekunden. BatchNorm, Klassifikator,
Optimierer und EarlyStopping bleiben erhalten. Die PyTorch-CfC-Zellgleichungen
werden über einen numerisch geprüften TensorFlow-Adapter verwendet.

Der erste CfC-Lauf (Seed1) erreicht **71,11 % Test-Accuracy** und **69,97 %
Macro-F1** auf denselben 758 Testfenstern, gegenüber 95,12 % / 95,24 % beim
LSTM. EarlyStopping nach 17 Epochen, Wiederherstellung von Epoche7.
Dieser direkte Austausch mit übernommenen Trainingseinstellungen liegt damit
24,01 Prozentpunkte unter der LSTM-Accuracy; keine CfC-Nachoptimierung anhand
dieses Testergebnisses durchgeführt.

## Weitere Varianten: CfC-NCP und LTC

Zusätzlich werden [CfC-NCP und LTC](liquid_comparison/README.md)
mit denselben 100 × 48-Fenstern, Splits, echten Zeitabständen und
Trainingseinstellungen getestet. CfC-NCP verwendet unsere AutoNCP-Variante
mit 70 Neuronen und sechs direkten Klassen-Ausgängen; LTC verwendet zwei
vollständig verbundene Schichten mit 70 → 35 Zuständen und sechs ODE-
Unterschritten. Beide Adapter sind gegen tatsächliche PyTorch-Zellen und
auf einem GPU-Trainingsbatch geprüft. Queue: zuerst CfC-NCP, danach LTC.

CfC-NCP ist abgeschlossen: **71,50 % Test-Accuracy**, **67,76 % Macro-F1**
nach33 Epochen (Gewichte aus Epoche23). LTC ist ebenfalls abgeschlossen:
**91,03 % Test-Accuracy**, **91,14 % Macro-F1**. Die automatische
Abschlussprüfung ist beendet; Details in der
[gemeinsamen Ergebnistabelle](liquid_comparison/RESULTS.md).

## CfC mit ursprünglichen 50×50-Eingaben

Zusätzlich wird der dichte CfC70→35 mit den ursprünglichen
50 Paketen × 50 Merkmalen trainiert. Der Datenbestand bleibt unverändert:
12.285 Trainings-, 1.365 Validierungs- und 1.517 Testfenster, exakt dieselben
wie beim ursprünglichen 50×50-LSTM. Seed1, Backbone64×1, tatsächliche
Zeitabstände in Sekunden, Adam0,001, Batch8 und ursprüngliches EarlyStopping.
Der 50-Merkmale-Adapter ist gegen tatsächliche PyTorch-Zellen einschließlich
Zustands-, Eingabe- und Zeitgradienten geprüft (maximal1,02e-6 absolute
Abweichung). Parameter gesamt42.244, davon42.144 trainierbar.

Lauf abgeschlossen nach22 Epochen; Bestgewichte aus Epoche12:
**71,85 % Test-Accuracy**, **71,30 % Macro-F1**, gegenüber94,00 % /93,93 % beim
50×50-LSTM. Die letzten zehn Pakete enthalten98,73 % der lokalen
Eingabesensitivität beim CfC, gegenüber34,37 % beim LSTM (erste64
Validierungsfenster). Kürzere Fenster beheben die Konzentration auf das
Fensterende in diesem Lauf somit nicht.

Lauf: `runs/cfc_70_35_original50x50_seconds_seed1/`; separate Initialisierung
unter `cfc_setup_50x50/`. Automatische Prüfung und Diagnose mit
`scripts/finalize_wisdom_cfc50.py` erfolgreich abgeschlossen, Status unter
`cfc_comparison_50x50/status.json`, [Ergebnisbericht](cfc_comparison_50x50/RESULTS.md).
Keine Wahl anhand der Testergebnisse.
Der Vergleich gegen100×48 ändert Fensterlänge und Unterträger gleichzeitig;
die Testfenster unterscheiden sich zwischen den Formaten.

## Aggregation der CfC-Zustände auf 50×50

Zur Untersuchung der Zustandsaggregation wird der arithmetische Mittelwert aller50 Ausgaben der
zweiten CfC-Schicht vor dem bestehenden Klassifikator getestet. Derselbe
50×50-Bestand, echte Sekundenabstände, Seed1, identische gespeicherte
Anfangsgewichte,42.244 Parameter und identische Trainingsregeln wie beim
CfC mit letztem Zustand. Keine Zeitgewichtung oder zusätzlichen Parameter.
Aggregation und Gleichheit der Anfangsgewichte wurden vor Trainingsstart
numerisch geprüft: `cfc_mean_comparison_50x50/aggregation_verification.json`.

Lauf: `runs/cfc_70_35_original50x50_mean_seconds_seed1/`. Automatischer
Abschluss mit `scripts/finalize_wisdom_cfc50.py --readout mean`; Status und
abschließender Bericht unter `cfc_mean_comparison_50x50/`. Diagnose auf
Trainings- und Validierungsdaten unter `cfc_mean_diagnostics_50x50/`.
Vergleich gegen den bestehenden CfC und LSTM auf denselben1.517 Testfenstern;
keine Wahl von Einstellungen anhand der Testwerte.

Abgeschlossen nach31 Epochen, Bestgewichte aus Epoche21: **89,06 %
Test-Accuracy**, **88,57 % Macro-F1**. Gegenüber dem letzten Zustand
(71,85 % Accuracy) gewinnt der Mittelwert17,21 Prozentpunkte; das LSTM liegt
bei94,00 %. Die lokale Gradientenmasse auf den letzten zehn Paketen sinkt
von98,73 % auf15,94 % (erste64 Validierungsfenster). Dies zeigt eine breitere
lokale Eingabesensitivität durch die geänderte Auslese, für sich allein
keine längere rekurrente Erinnerung. Kennzahlen, Fensterreihenfolge,
Konfigurationsgleichheit und Reload-Diagnose sind geprüft.
[Ergebnisbericht](cfc_mean_comparison_50x50/RESULTS.md).

## LSTM mit Zustandsmittelwert auf50×50

Laufverzeichnis: `runs/har_rnn_70_35_original50x50_mean_seed1/`.
Einzige Architekturänderung zum ursprünglichen LSTM70→35: Mittelwert über
alle50 Zustände der zweiten Schicht vor Dense6. Parameterzahl49.136;
Seed1, identische Anfangsgewichte und derselbe50×50-Bestand sowie dieselben
Optimierer- und EarlyStopping-Regeln. Die Gleichheit der Anfangsgewichte
und die Aggregation sind vorab numerisch geprüft.

Automatische Abschlussprüfung: `scripts/finalize_wisdom_lstm_mean.py`.
Status und abschließender Vergleich aller vier Varianten unter
`lstm_mean_comparison_50x50/`; Diagnose mit neu geladenen Modellen auf
Training/Validierung unter `lstm_mean_diagnostics_50x50/`. Einmalige
Testauswertung nach dem regulären Trainingsende, keine Test-basierte Auswahl.

## Kleinere Lernrate für LSTM und CfC

Lernratenvergleich: Beide Modelle werden mit Adam-Lernrate 0,0003 statt 0,001 getestet.
Ausgangspunkt sind die50×50-Modelle mit Mittelwert aller Zustände der zweiten
Schicht. Sonstige Trainingsregeln bleiben gleich: Seed1, Batch8,
maximal100 Epochen, ursprüngliches EarlyStopping und derselbe vorbereitete
Datenbestand. Gleiche Initialisierung innerhalb jeder Modellfamilie;
CPU/GPU-Rundung wird bei LSTM berücksichtigt. Keine weiteren Einstellungen
werden anhand der Testwerte ausgewählt.

Durable Queue: `scripts/run_wisdom_lower_lr.py`; zuerst LSTM, dann CfC:
`runs/har_rnn_70_35_original50x50_mean_lr3e4_seed1/` und
`runs/cfc_70_35_original50x50_mean_seconds_lr3e4_seed1/`.
Die Namen `lr3e4` stehen hier für0,0003 (3×10⁻⁴); der genaue Wert steht
in jedem `config.json` unter dem serialisierten Optimierer.
Status unter `lower_lr_comparison_50x50/status.json`; Abschlussbericht nach
Trainingsende unter `lower_lr_comparison_50x50/RESULTS.md`. Der automatische
Vergleich prüft Einstellungen und Testfenster, berechnet gespeicherte
Testkennzahlen nach und diagnostiziert die neu geladenen Modelle nur auf
Trainings- und Validierungsdaten. Keine neue Hyperparametersuche.

Beide Läufe und die Abschlussprüfung sind abgeschlossen. Mit0,0003 erreicht
LSTM94,79 % Test-Accuracy und94,79 % Macro-F1 (71 Epochen, Gewichte aus61),
CfC93,01 % und92,98 % (56 Epochen, Gewichte aus46). CfC verbessert sich um
3,96 Prozentpunkte Accuracy gegenüber0,001; der LSTM-Abstand sinkt auf
1,78 Prozentpunkte. LSTM bleibt auf dieselbe Rundung unverändert. Ein
NumPy-bool/JSON-Speicherfehler der Abschlussprüfung wurde korrigiert;
gespeicherte Modelle wiederverwendet, kein erneutes Training.
[Ergebnisbericht](lower_lr_comparison_50x50/RESULTS.md).

## Mehrere Trainings-Seeds bei Lernrate0,0003

Zur Prüfung der Seed-Abhängigkeit werden die Seeds 1, 2 und 3
je Modell mit 50×50-Eingaben und Mittelwertbildung verwendet; Seed 1 wird aus den
abgeschlossenen Läufen übernommen. Vier neue Läufe: zuerst LSTM2, CfC2,
dann LSTM3, CfC3. Datenaufteilung bleibt unverändert; variiert werden
Initialisierung und Trainingsreihenfolge. Keine Zeitskalierung oder weiteren
Hyperparameteränderungen. CfC verwendet eigene tatsächlich aus PyTorch
erzeugte Initialisierungen pro Seed; Ausgaben und Gradienten für Seed2/3
gegen den TensorFlow-Adapter geprüft.

Queue und automatische Prüfung: `scripts/run_wisdom_multiseed.py`.
Status und Protokoll unter `multiseed_comparison_50x50/`; nach Abschluss
`RESULTS.md`, `comparison.json` und `comparison.csv` mit allen sechs Läufen
und Mittelwert sowie Stichprobenstandardabweichung (ddof1) pro Modell.
Testfenster, Konfigurationen, unterschiedliche Initialisierungen und
gespeicherte Modelle werden überprüft. Keine Auswahl des besten Seeds;
die Streuung beschreibt ausschließlich Training auf derselben Aufteilung.

## Nachtpaket mit CfC-NCP und LTC

Erweiterung um weitere CfC-NCP/LTC-Versuche:
[Nachtpaket](overnight_50x50/README.md).19 neue Trainingsläufe: sechs für
CfC-NCP/LTC (Seeds1–3,50×50, Mittelwertbildung, Adam0,0003), neun für drei
CfC-Zeitvarianten mit je drei Seeds und vier für LSTM/CfC-Seeds4/5.
Danach Validierungsdiagnose mit identischen gespeicherten Verlustmasken
für alle vier Modellfamilien (Seeds1–3,10/30/50/70 % zufällige bzw.
zusammenhängende Verluste, drei Maskenwiederholungen).

Neue Zeit- und Liquid-Varianten werden ausschließlich auf Validierung
verglichen. Bestehende Seed1–3-Testwerte werden für die Erweiterung auf fünf
LSTM/CfC-Seeds wiederverwendet. Vorab numerisch geprüft: neue Zellen,
Mittelwertbildung, Anfangsgewichte, variable Sequenzlängen, Trainingsschritt,
Verlustmasken und korrekte Zeitabstände nach Paketentfernung.

Queue: `scripts/run_wisdom_overnight.py`;
[Status](overnight_50x50/status.json),
[Protokoll](overnight_50x50/protocol.json),
[Zwischen-/Ergebnisbericht](overnight_50x50/RESULTS.md).
Geschätzt6–10 Stunden, abhängig von EarlyStopping und Auswertung.

## Zeitinformation bei Paketverlust

Die vier vorhandenen CfC-Zeitvarianten werden mit
Trainings-Seeds1–3 auf denselben gespeicherten Verlustmasken verglichen.
Zusätzlich Austausch der Zeiteingaben bei unveränderten Gewichten:
echte Abstände, konstante Abstände und nominale Abstände mit bekannter
simulierter Fehlpaketzahl. Kein neues Training, ausschließlich Validierung.
900 Fälle mit unveränderten Kontrollbedingungen und gespeicherten
Vorhersagen. [Versuchsplan](time_packet_loss/README.md),
[Status](time_packet_loss/status.json), [Ergebnisse](time_packet_loss/RESULTS.md).

Abgeschlossen:900 eindeutige Fälle, zwölf Modell-Reloads und alle Gruppen
mit drei Trainings-Seeds geprüft. Bei identischen Sekunden-CfC-Gewichten
erreichen echte/konstante Abstände bei70 % zufälligen Verlusten86,24/86,15 %,
bei70 % Blockverlusten85,84/85,96 %. Kein klarer Robustheitsgewinn durch
die echten Δt in dieser Konfiguration. Normierte echte Abstände erreichen
im nativen Vergleich82,98/85,71 %, konstant1 trainierte Modelle86,41/86,52 %.
[Zusammenfassung](time_packet_loss/SUMMARY.md).

## Versuch3: Training mit Paketverlusten

Zusätzlicher Vergleich: [sechs gepaarte CfC-Läufe](loss_augmented_training/README.md)
mit echten bzw. konstanten Sekundenabständen, Seeds1–3, Mittelwert,
Adam0,0003. Training mischt0/10/30/50/70 % echte Paketentfernung, zufällig
oder als Block. Gleiche Initialisierung und Masken innerhalb eines Seeds;
Masken und Reihenfolge je Epoche erneuert, kein Padding.
Modellwahl auf einer festen gemischten Verlust-Validierung (Masken-Seed202).
Danach automatisch450 Inferenzfälle mit den bisherigen Auswertungsmasken
101–103. Ausschließlich Validierung, keine neue Testauswertung.
[Status](loss_augmented_training/status.json),
[Trainingsbericht](loss_augmented_training/RESULTS.md),
[Auswertung](loss_augmented_training/evaluation/RESULTS.md).
