# EHUNAM-Visualisierungen

## Fensterqualität im Thesis-Layout

`scripts/plot_ehunam_window_quality_thesis.py` erzeugt ausschließlich
`window_quality_analysis.pdf`, ohne CSV-Ausgaben. Format: 15 × 11 cm,
Computer Modern Roman, 12 pt. Oben wird die Paketanzahl aller 16.680 Fenster
als Histogramm mit Prozentanteilen gezeigt. Unten stehen die Prozentanteile
mit weniger als 10, 100, 250 beziehungsweise 500 Paketen. Beide Diagramme
fassen Training, Validierung und Test aus dem Manifest
`data/manifests/ehunam/loso/fold_test_f.csv` zu einer Datenreihe zusammen.
Jede eindeutige Fenster-ID wird genau einmal berücksichtigt; die Schwellen
werden nur ausgewertet, die Daten selbst werden nicht gefiltert.

## Fensterlängen im Thesis-Layout

`scripts/plot_ehunam_window_length_thesis.py` regeneriert
`window_length_analysis.pdf` mit 15 × 19,3 cm, Computer Modern Roman und 12 pt.
Spalten: Aktivitäten S, W und F; Zeilen: 0,5, 1, 2, 3 und 5 Sekunden.
`n` bezeichnet die Paketanzahl. Die relative Variation wird nicht im Plot
angezeigt, bleibt aber in der vorhandenen Statistik-CSV erhalten.
Die dargestellten Aufnahmen stammen unverändert aus MC1_05, Person a,
Empfänger 1; ihre Auswahl ist im Skript festgehalten. Gelöschte CSV-Dateien
werden nicht wieder angelegt. Die Heatmap-Normalisierung und die zeitliche Pixelmittelung
bleiben erhalten. Die gemeinsame Farbskala liegt unter den Heatmaps.
Alle Heatmaps und der Farbbalken verwenden dieselbe Normierung von −3 bis +3:
KIT-Blau `#4664AA` bei −3, Hellgrau `#F7F7F7` bei 0 und KIT-Rot `#A22223`
bei +3, mit linear interpolierten Farben dazwischen.

## Einzelnes Histogramm für unregelmäßige Abtastung

`scripts/plot_ehunam_irregular_sampling.py` erzeugt
`figures/ehunam/sampling_irregular.pdf` mit 15 × 6,5 cm und 12 pt Computer
Modern Roman. Verwendet werden alle lokalen Einzelaktivitätsaufnahmen der
Sets MC1_05 und MC1_06 mit den Aktivitätscodes W, S, J, T, G und F, einschließlich
aller Empfänger. Zeitstempel werden mit der Modellpipeline-Gültigkeitsmaske
bereinigt; Differenzen werden ausschließlich innerhalb einer Datei gebildet.
Die Abstände beider Sets werden zu einer gemeinsamen Verteilung mit 60
Histogrammklassen bis zum gepoolten 99-%-Quantil zusammengefasst und auf
100 % aller positiven Abstände normiert dargestellt.
Die x-Achse zeigt den Bereich von 0 bis zum gepoolten 97-%-Quantil; darin liegen
97 % aller positiven Abstände. Die übrigen 3 % liegen außerhalb des sichtbaren
Bereichs. Die Histogrammklassen und die Normierung auf alle Abstände bleiben
erhalten. Abstände oberhalb des 99-%-Quantils sind auch nicht im
Histogrammbereich enthalten. Die Gewichtung
erfolgt nach Paketabständen, nicht gleichmäßig nach Aufnahmen. Die begleitende
`sampling_irregular.json` dokumentiert Dateiauswahl, Anzahl und Kennwerte.
Der Diagrammtitel entfällt. Es wird keine PNG erzeugt.

## Beispiel aus MC1_05 im Thesis-Layout

`figures/ehunam/csi_mc1_05_example.pdf` zeigt Person a, Aktivität J (Springen),
Empfänger 1 aus `MC1_05_1_HAR_a_J_#_#_01.mat`. Die beiden Achsen zeigen
unveränderte CSI-Amplituden eines aktiven Subträgers und die Paketabstände
über die ersten fünf Sekunden. Es wird weder geglättet noch interpoliert oder
unterabgetastet. Format: 15 × 12 cm, Computer Modern Roman,
12 pt. Es werden ausschließlich PDFs gespeichert.
Die Paketabstände werden auf linearen Achsen dargestellt: einmal über den
gesamten Wertebereich und zusätzlich vergrößert von 0 bis 5 ms. Rund 95 % liegen
im gezeigten Ausschnitt unter 2 ms, einzelne Lücken reichen bis etwa 52 ms.
Die Gesamtansicht zeigt alle Paketabstände. Große Werte werden nicht gesondert
hervorgehoben. Das Format mit der zusätzlichen Detailachse beträgt 15 × 12,3 cm.
Gesamttitel und Legende entfallen; Aufnahmeinformationen und der dargestellte
Subträger 7 gehören in die LaTeX-Bildunterschrift.

```bash
.venv/bin/python scripts/plot_ehunam_mc1_05_example.py
```

Visualisierungen fuer CSI-Amplituden, Phasen, Zeitabstaende und Metadaten des
EHUNAM-Datensatzes.

Ausfuehren aus dem Projektverzeichnis:

```powershell
.\.venv\Scripts\python.exe -m src.visualization.ehunam
```

Unter Linux/macOS entsprechend:

```bash
.venv/bin/python -m src.visualization.ehunam
```

Die vektorbasierten PDF-Dateien werden standardmaessig unter
`figures/ehunam/` gespeichert. Mit `--data-root` und `--output-dir` lassen
sich Ein- und Ausgabeverzeichnis anpassen. Fuer die Signalplots werden die
grossen CSI-Dateien selektiv geladen und fuer die Darstellung ausgeduennt;
die zugrunde liegenden Messwerte bleiben unveraendert.

Eine einzelne Aufnahme wird mit einem Positionsargument visualisiert. Der Pfad
muss wegen der `#`-Zeichen in Anfuehrungszeichen stehen:

```bash
.venv/bin/python -m src.visualization.ehunam \
  "data/raw/ehunam/regular/MC1_01A_1_HAR_a_J_#_#_01.mat"
```

Die Uebersicht zeigt CSI-Amplituden ausgewaehlter variierender Subtraeger und
den Verlauf von `delta_t`. Nicht endliche, negative oder
nicht streng ansteigende Zeitstempel werden nur fuer die Darstellung maskiert und
im Titel ausgewiesen. Die MAT-Rohdaten werden nie veraendert.

Vor der Auswahl der vier dargestellten Subtraeger werden inaktive OFDM-Spalten
mit den Referenzmasken aus `Subcarrier.m` des EHUNAM-Projekts ausgeschlossen. Bei
den lokalen MC1-Aufnahmen bleiben dadurch 56 von 64 Subtraegern bei 20 MHz und
241 von 256 Subtraegern bei 80 MHz uebrig. Aus diesen aktiven Subtraegern werden
vier deterministisch ueber das Frequenzband verteilte Beispiele dargestellt.

CSI-Amplituden und der zeitliche `delta_t`-Plot verwenden alle gueltigen Frames.
Bei grossen Aufnahmen werden die dichten Datenlayer
innerhalb der PDF rasterisiert, damit keine Messwerte durch Subsampling verloren
gehen. Achsen, Beschriftungen und Legenden bleiben vektorbasiert. Stem-Linien
werden nur bei kleinen Aufnahmen gezeichnet, da sie bei zehntausenden Frames zu
einer geschlossenen Farbfläche verschmelzen wuerden. Bei dichten Aufnahmen werden
die groessten 0,5 % der Zeitabstaende zusaetzlich mit dunklen Punkten und Stems
hervorgehoben, waehrend alle uebrigen Werte als Punktwolke erhalten bleiben.
