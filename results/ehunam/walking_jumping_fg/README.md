# Gehen und Springen: EHUNAM F/G, receiverweise Fehlerprüfung

Die vorhandenen Checkpoints beider CfC-Varianten wurden ohne neues Training
auf allen Geh-/Springfenstern der Testpersonen F/G aus Set06 und allen vier
Empfängern ausgewertet. Je Modell/Person drei Seeds: insgesamt12Checkpoints.
Die jeweiligen Fold-Normalisierungen und Best-Val-Loss-Gewichte bleiben
unverändert. Keine vollständigen Macro-F1-Metriken, sondern klassenbezogener
Recall und Verwechslung in die jeweils andere der zwei Aktivitäten.

## Empfängerauswahl

Gewählt wird der Empfänger mit der höchsten mittleren Verwechslung
W->J/J->W des dichten CfC für Person G; beide Richtungen und Seeds gleich
gewichtet. Ergebnis: Empfänger2. Diese Auswahl erfolgt anhand bekannter
Testergebnisse, ist also explorativ und keine unabhängige Bestätigung.
Empfänger1 aus dem früheren Vergleich wird nicht einfach weiterverwendet.

Verwechslungsraten für Set06/Empfänger2, über drei Seeds gemittelt:

| Modell | Person | Gehen -> Springen | Springen -> Gehen |
|---|---|---:|---:|
| Dichter CfC | F |10,56%|45,56%|
| Dichter CfC | G |52,78%|22,03%|
| CfC-AutoNCP | F |4,44%|13,33%|
| CfC-AutoNCP | G |35,00%|3,95%|

Die verstärkte G-Verwechslung bestätigt sich vor allem in Richtung
Gehen->Springen. Beim dichten CfC tritt sie in jedem Seed auf
(60,00/40,00/58,33%). AutoNCP streut stärker(11,67/11,67/81,67%).
Die Gegenrichtung ist bei G NICHT häufiger als bei F. Folglich ergibt sich
kein allgemeiner Nachweis, dass beide Aktivitäten bei G insgesamt ähnlicher
oder schwieriger zu unterscheiden seien. Der Fehler ist modell- und
richtungsabhängig. Dies ist bei der Bildinterpretation ausdrücklich zu nennen.

## Neue Vergleichsabbildungen

- figures/ehunam/walking_jumping_fg/walking_jumping_fg_model_input.pdf:
  2x2Heatmaps, oben F/unten G, links Gehen/rechts Springen. Originale
  Modellvorverarbeitung mit fold-spezifischer Trainingsstandardisierung.
- figures/ehunam/walking_jumping_fg/walking_jumping_fg_amplitude.pdf:
  identische Ausschnitte mit Amplituden vor Standardisierung, gemeinsame
  Farbskala ohne unterschiedliche Fold-Referenzen.

Beide ausschließlich PDF,16x12cm, Computer Modern Roman12pt. Jeweils drei
Seiten:29–30s zuerst,10–11s und48–49s zur ergänzenden Sichtprüfung danach.
Die Zeiten folgen vorab festgelegten Quantilen der gemeinsamen Fenster,
nicht gezielt ausgewählten Fehlern oder auffälligen Amplituden. Alle vier
Felder einer Seite verwenden denselben Zeitbereich, Empfänger und Set sowie
alle241aktiven Subträger. Keine zeitliche Interpolation. Die Rasterzellen
berücksichtigen die echten Ankunftszeiten, nicht nur Paketindizes.

Die gemeinsame Farbskala gilt über ALLE Seiten der jeweiligen PDF.
Modellinput: symmetrischer Betrag99%-Quantilbereich. Amplitude: gemeinsamer
1-/99%-Quantilbereich. Außerhalb liegende Werte werden farblich gesättigt,
nicht entfernt. Modellinput bei F/G nutzt unterschiedliche, jeweils nur aus
dem Foldtraining ermittelte Standardisierungen. Deshalb gibt es zusätzlich
die unstandardisierte Ansicht. Keine pro-Aufnahme-Neuskalierung.

Die drei Ausschnitte stammen aus derselben physischen Aufnahme je Person
und Aktivität. Sie sind KEINE unabhängigen Wiederholungen. Die Aufnahmen
der beiden Aktivitäten sind nicht bewegungsphasengleich ausgerichtet.
Auch ein sichtbares Muster wäre keine Erklärung der internen
Modellentscheidung; mögliche Personen-, Aufnahme- und Fold-Modell-Einflüsse
sind nicht kausal getrennt.

## Daten und Reproduktion

- receiver_metrics.csv:96Zeilen, zwei wahre Klassen x vier Empfänger x
  zwölf Checkpoints, mit vollständiger Verteilung auf sechs vorhergesagte Klassen.
- selected_receiver_summary.csv und comparison_summary.json: Mittelwerte,
  Empfängerauswahl, Einzel-Seed-Verwechslungen, genaue Fenster-IDs und Farbgrenzen.
- predictions/: Vorhersage je Testfenster für die zwölf Checkpoints.
- protocol.json: Auswahlregeln, Einschränkungen, Prüfwerte vorhandener Gewichte.
- source_snapshot/: finales Auswertungsskript.

```bash
.venv/bin/python scripts/compare_ehunam_walking_jumping_fg.py
.venv/bin/python scripts/compare_ehunam_walking_jumping_fg.py --plots-only
```

Auswertung vollständig abgeschlossen. PDF-Seitengröße, eingebettete Schriften
und Textgrenzen aller drei Modellinput-Seiten wurden geprüft. Farbskalenlabel
ist innerhalb der Seite. Kein PNG und keine zusätzliche Rastervorschau erzeugt.
