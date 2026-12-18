# CommCSI-HAR / FuseFi: Prüfung vom22.10.2026

Fachlich geeigneter HAR-Kandidat mit expliziten unregelmäßigen Zeitstempeln.
Praktischer Datenzugang bleibt unbestätigt: öffentliches Modellrepository
vorhanden, aber im geprüften Material kein Datendownload gefunden. Kein
Training und keine Auswertung realer CommCSI-HAR-Daten durchgeführt.

## Datensatz laut aktueller Publikation

| Merkmal | Angabe |
|---|---|
| Aufgabe | HAR, sechs Klassen: Gehen, Laufen, Boxen, Händewinken, Sitzen, Armkreisen |
| Personen | acht, vier weiblich/vier männlich |
| Umfang | 96 Minuten;1.440 nicht überlappende Viersekundenfenster |
| Umgebung | ein Büro; Videostreaming auf zwei Smartphones erzeugt normalen WLAN-Verkehr |
| Erfassung | zwei Nexmon/Raspberry-Pi-Sniffer,2,4/5 GHz, native Paketzeitstempel |
| Referenzprotokoll | segmentbasierte, personengemischte80/20-Aufteilung; Training nochmals80/20; fünf Seeds |

Quelle: [FuseFi, aktuelle Fassung v2](https://arxiv.org/html/2512.22143v2),
Abschnitte V-A/V-B. Früherer Titel: UniFi; aktuelle Journalfassung:
IEEE Internet of Things Journal2026, DOI10.1109/JIOT.2026.3731514.

Publizierter Vergleich auf derselben baselinekompatiblen Teilmenge:
LSTM77,8 %, GRU-D77,7 %, GRU-ODE-Bayes82,3 %, FuseFi88,1 %.
Das vollständige Multiband-System erreicht96,88 %, nach Interpolation92,29 %.
Diese Vergleiche ändern Architektur bzw. Signale; sie isolieren genaue Δt
nicht. Die neue Fassung berichtet zudem nur41,6 % im LOSO-Vergleich gegenüber
96,9 % beim personengemischten Split. Quellen: Abschnitte V-C/V-D.

## Datenzugang tatsächlich geprüft

- [Projektseite](https://nesl.github.io/FuseFi/) direkt per HTTP geprüft:
  verlinkt nur Paper und Code, keinen Datenhost.
- [Repository](https://github.com/nesl/FuseFi) auf Commit
  `b69e93062aa0d6e9a424876423df8a0cb77e3ee5` vom04.09.2026 festgehalten.
  Vollständiger Dateibaum:13 Dateien, keine Datensegmente oder Datenarchive.
- Öffentliche Branches: ausschließlich `main`; GitHub-Releases:0.
- README und Projektseitentext enthalten keinen Datenlink. Der Datenleser
  verweist auf eine Data-Sektion im README, die im geprüften Stand fehlt.
- Auch unter den Links der aktuellen Paper-HTML-Fassung kein üblicher
  Datensatzhost gefunden. Zusätzliche Websuche nach Datensatzname/Download
  ergab keinen verifizierbaren Download.

Dies belegt nur die fehlende Auffindbarkeit im geprüften Material, nicht,
dass die Autoren Daten grundsätzlich nicht bereitstellen. Nachweise:
`access_checks.json`, `branches.json`, `tree.json`, `project_links.json`,
`paper_v2_links.json` und `source_manifest.json`.

## Code und Reproduzierbarkeit

Geprüft wurden die vier Python-Quelldateien statisch einschließlich
Syntaxprüfung per AST; kein fremder Repository-Code wurde ausgeführt.

- `src/models.py`: Zeit-/Werteinbettung und Attention auf64 Referenzzeiten,
  anschließend GRU und MLP. Eine reine Ersetzung dieser GRU durch CfC würde
  bereits auf eine Referenzzeitachse projizierte Daten verarbeiten und wäre
  kein direkter Test des CfC auf den nativen unregelmäßigen Paketen.
- `src/testbed_dataset.py`: liest vorbehandelte `.mat`-Dateien je Aktivität.
  Erwartet Amplituden und Zeitvektoren für zwei Nodes und je drei NSS-Ströme.
  Default mit Subcarrier-Selektion ergibt anhand der hinterlegten Listen
  voraussichtlich88 vereinigte Merkmale; tatsächliche Dateiformate konnten
  mangels Daten nicht geprüft werden.
- `src/utils.py`: vereinigt Zeitachsen, verwendet Beobachtungsmasken und
  entfernt je Strom eng aufeinanderfolgende Pakete mit10-ms-Schwelle.
  Sekunden sind damit die vom Code erwartete Eingabezeiteinheit; tatsächliche
  Einheit und Auflösung bleiben ohne Datendateien ungeprüft. Normalisierung
  verwendet Trainingsstatistiken. Ausgabe hat sieben Logits trotz sechs
  Aktivitätslabels; diese Implementierungsentscheidung muss beim Nachbau
  dokumentiert werden.
- `src/tanenc_classification.py`: öffentliches Training/Evaluation vorhanden;
  berichtet mehrere Auswahlmetriken einschließlich des besten Testwerts.
  EarlyStopping wird nur protokolliert, nicht durch Abbruch durchgesetzt.
  Modellzustände werden optional periodisch, nicht automatisch bei bestem
  Validierungsverlust gespeichert. Für eigene Vergleiche vorher ein eindeutiges
  Validierungs-Auswahlkriterium festlegen.
- Im kleinen Repository keine Implementierungen der zusätzlich im aktuellen
  Paper verglichenen LSTM-/GRU-D-/GRU-ODE-Bayes-Baselines und keine MATLAB-
  Vorverarbeitung gefunden. Die verfügbare PyTorch-Pipeline setzt deren
  vorbereitete MAT-Ausgaben voraus.
- Der Reader liefert Aktivitätslabels, keine Personenlabels. Für reproduzierbares
  LOSO benötigen wir zusätzliche Personen-/Aufnahmezuordnung.

## Empfehlung

Als Kandidat weiterführen, aber vor Modellumbauten den Datenzugang klären.
Benötigt werden mindestens die vorbereiteten MAT-Dateien mit trainval/test-
Zuordnung, native Zeitstempel und deren Einheiten sowie Personen-/Aufnahme-IDs.
Für eine exakte Reproduktion zusätzlich die Vorverarbeitung und Definition
der baselinekompatiblen Teilmenge erfragen. Es wurde keine Nachricht an
Autoren gesendet.

Danach zuerst Originalcode auf festgelegtem Validierungskriterium
reproduzieren. Anschließend CfC/LSTM auf denselben nativen Beobachtungen
vergleichen und echte gegen konstante Zeitabstände ablatieren. Die bisherigen
Publikationen garantieren weder einen CfC-Vorteil noch die Notwendigkeit
genauer Zeitabstände für diese HAR-Aufgabe.
