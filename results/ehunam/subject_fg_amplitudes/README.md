# Explorative Amplitudenprüfung: EHUNAM Personen F und G

Ausgangspunkt sind die vorhandenen Test-Konfusionsmatrizen des dichten CfC.
Gehen (W) hat dort die größte Differenz im Recall zwischen F und G:
55,04 versus23,57 Prozent. Bei G werden35,29 Prozent der Geh-Fenster als
Springen (J) erkannt; bei F sind es30,73 Prozent. Gepoolt über drei
Trainings-Seeds, alle verfügbaren Testaufnahmen und Empfänger.
Die Aktivität wurde explorativ anhand bereits bekannter Testergebnisse gewählt.

## Vergleichbare Aufnahmeauswahl

Set06, Empfänger1, Gehen für beide Personen. Drei Fenster10–11,29–30 und
48–49Sekunden, durch festgelegte zeitliche Quantile der gemeinsamen
Fensterindizes bestimmt. Keine Auswahl auf Basis der Signale oder Vorhersagen.
241 aktive Subträger, gültige native Pakete, keine zeitliche Interpolation.
Heatmap-Zellbreiten berücksichtigen die tatsächlichen Ankunftszeiten.

Es gibt nur EINE unabhängige Geh-Aufnahme pro Person in diesem Set.
Die drei Ausschnitte sind keine Aufnahmewiederholungen. F hat zusätzlich
eine Geh-Aufnahme aus Set05; G hat nur Set06. Die vier Receiver pro
Aufnahme sind gleichzeitige Ansichten derselben Durchführung.

## PDF-Abbildungen

- figures/ehunam/subject_fg_amplitudes/walking_fg_model_input.pdf:
  Modellvorverarbeitung, pro Person ihre eigene ausschließlich aus dem
  zugehörigen Fold-Training bestimmte kanalweise Standardisierung.
  Dieselben Standards wie in den Modellen; F/G haben unterschiedliche
  Normierungsreferenzen. Gleiche symmetrische Farbskala für alle sechs Felder.
- figures/ehunam/subject_fg_amplitudes/walking_fg_amplitude.pdf:
  Dieselben gültigen Amplituden vor Standardisierung auf gemeinsamer Farbskala.
  Damit sind Unterschiede nicht ausschließlich durch die unterschiedlichen
  Fold-Standardisierungen verursacht. Kein zusätzliches Glätten/Filtern.

Beide16x11cm, Computer Modern Roman12pt, ausschließlich PDF. Farbgrenzen
werden gemeinsam über alle dargestellten Fenster bestimmt: Betrag99%-Quantil
für standardisierte Werte, 1-/99%-Quantil für Amplituden. Begrenzte Werte
werden nur farblich gesättigt, nicht aus den Daten entfernt. Grenzen und
Anteile stehen in protocol.json. Keine aufnahmeweise Neunormalisierung.
PDF-Seitengröße, eingebettete Schriften und Textgrenzen wurden geprüft.

## Kontrolle mit den tatsächlichen Modellvorhersagen

12 unveränderte Best-Val-Loss-Checkpoints: dichter CfC/AutoNCP, F/G,
Seeds1/2/3. Keine neuen Trainings. Alle Geh-Fenster von Set06/Receiver1
werden ausgewertet (F59, G60). Keine weiteren Klassen ausgewertet;
daher ausschließlich Recall bzw. Verwechslungsverteilung dieser Klasse,
KEIN vollständiger Macro-F1 und keine Gesamt-Accuracy über alle Aktivitäten.

Ergebnis über drei Seeds:

| Modell | F Recall | G Recall |
|---|---:|---:|
| Dichter CfC |74,58% |10,56% |
| CfC-AutoNCP |18,64% |11,67% |

Die Schwierigkeit bei G bestätigt sich für den dichten CfC auch innerhalb
der vergleichbaren Teilmenge. Die oft genannte Gehen-zu-Springen-Verwechslung
aus der Gesamtmatrix darf jedoch nicht auf diesen Receiver übertragen werden:
In dieser Teilmenge hängen die verwechslten Klassen stark vom Seed ab.
AutoNCP erkennt Gehen auch bei F schlecht. Somit ist dies KEIN belegter
gemeinsamer Fall einer von beiden Modellen gut erkannten Aktivität bei F.

Auch die Amplituden unterscheiden sich zwischen den beiden Aufnahmesets
derselben Person: Receiver1/Gehen hat bei F einen Median von ungefähr694,28
in Set05 und371,18 in Set06; G/Set06 liegt bei344,26. Diese deskriptiven
Werte erklären keine Klassifikationsentscheidung und lassen sich nicht
allein der Person zuschreiben. Aufnahmebedingungen, Person, Fold-Normierung
und separat trainierte Fold-Modelle sind nicht kausal getrennt.

Die Sichtprüfung bietet Beispiele und quantitative Hinweise auf
Aufnahmeabhängigkeit, aber keinen wiederholten Nachweis über unabhängige
gleichartige Durchführungen. Für die Diskussion daher nur als explorative
Illustration mit dieser Einschränkung verwenden, nicht als Ursache des
F/G-Leistungsunterschieds oder Beleg schlechter Datenqualität.

## Dateien und Reproduktion

protocol.json: Fenster-IDs, Normalisierungen, Farbbereiche, Auswahlregel,
Quellen-/Checkpoint-Prüfsummen und Einschränkungen.
activity_selection.csv: klassenweiser Recallunterschied im dichten CfC.
recording_statistics.csv: Geh-Aufnahmestatistiken aller vorhandenen
Sets/Receiver; keine unabhängige Stichprobe pro Fenster/Empfänger.
matched_walking_metrics.csv: einzelne Recall-/Verwechslungsergebnisse.
matched_summary.json: Mittelwerte und Seed-Streuung, keine Signifikanztests.
predictions/: IDs und Vorhersagen für jedes verwendete Modell.
source_snapshot/: ausführendes Skript. Die ausgewerteten Gewichte bleiben unverändert.

```bash
.venv/bin/python scripts/compare_ehunam_subjects_fg.py
.venv/bin/python scripts/compare_ehunam_subjects_fg.py --infer
```

Die Auswertung ist abgeschlossen. Der erste Versuch wurde wegen des
Metadatenfeldes sample_id statt window_id korrigiert und vollständig neu
ausgeführt; initial_inference_metadata_failure.log dokumentiert ihn.
