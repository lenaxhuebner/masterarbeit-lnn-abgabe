# Weitere Suche nach Abschluss von DeepSeg

**Aktuelle Auswahl, 21.10.2026:** WISDOM wurde als nächster
Datensatz festgelegt. Ausgangspunkt ist die öffentliche unkomprimierte
LSTM-Code-/Artefaktreferenz `har_rnn_70_35` mit 50 × 50 Eingaben.
[Entscheidung und Versuchsrahmen](../../../wisdom/README.md),
[verifizierte Zuordnung](WISDOM/assignment_20261021/README.md).
Die folgenden Einträge dokumentieren die vorausgehende Suche.

**Nachtrag:** SiMWiSense wurde zusätzlich zur Reproduktion ausgewählt.
Einzelner Empfänger liefert ein Aktivitätslabel für seine zugeordnete Zielperson;
gleichzeitig aktive andere Personen sind deshalb kein pauschaler Ausschlussgrund.
Gezielte Raw-PCAP-Aufbereitung und automatischer CNN-Lauf für Classroom/M1/242
gestartet. DatenprobeA einschließlich Original-C-Decodervergleich erfolgreich;
aktueller Stand und Abweichungen: [Reproduktionsversuch](../../../simwisense/README.md).
Die nachstehenden Einschränkungen dokumentieren den ursprünglichen Suchstand.

Stand 19.10.2026. Auswahlkriterien sind mehrere Versuchspersonen, originale
Paketmessungen mit Zeitbezug und ein veröffentlichtes, mit Code belegtes
HAR-Klassifikationsergebnis als Ausgangspunkt für LSTM/CfC. Offizieller
Ausgangsklassifikator darf CNN oder Transformer sein. Kein neuer Trainingslauf
gestartet, keine großen Datenarchive heruntergeladen. Quelltexte/Papers und
kleine öffentliche Metadatenantworten gespeichert.

DeepSeg nicht weiterverfolgt und Datensätze gelöscht;
3DO ausgeschlossen wegen nur einer Versuchsperson. WiFall bleibt Kandidat.

## SiMWiSense: bevorzugte nächste Datenprobe, noch keine Reproduktionszusage

- Original: https://github.com/kfoysalhaque/SiMWiSense
- Commit `b15c2548c22c7bbdf8fc78c60397c4d75aa9a237`.
- Paper: DOI10.1109/WoWMoM57956.2023.00019, lokal `SiMWiSense/paper.pdf/.txt`.
- Drei gleichzeitig aktive Personen, 20 Aktivitäten, drei Umgebungen.
  Nicht mit einem großen personenübergreifenden Benchmark gleichsetzen.
- Direkt ausgewiesenes HAR-Ergebnis mit Baseline-CNN: Paper AbschnittIV.B,
  Figure12, im Mittel Office98.51%, Classroom97.37%, Kitchen97.49%.
  Das sind Autorenresultate, keine eigenen Messungen. Nicht mit den getrennten
  FREL-Few-shot-Adaptationsergebnissen oder Subject-ID-Werten verwechseln.
- `baseline_fine_grained.py` bildet die 20-Klassen-Aufgabe ab: 50 Pakete,
  wählbare Unterträgerzahl bis242, zwei reelle Eingangskomponenten;
  15 Epochen, Batch64, Adam0.01, eigenes Val- und Test-CSV,
  Checkpoint nach Val-Loss. Der Generator zerlegt komplexe CSI in Real/Imaginär,
  keine bereits berechneten Dopplerspektren erforderlich.
- Originale PCAPs laut Datenbeschreibung; `readpcap.m` liest für jedes Frame
  `ts_sec` und `ts_usec`. Die CSI-MATs/Fenster speichern diese Zeiten nicht
  automatisch mit. Raw→CSI plus Zeitzuordnung muss an einem PCAP geprüft werden;
  keine Behauptung, dies sei bereits am Datensatz gemessen.
- Zeitaufteilung: `csi2batches_SimWiSense_fine_grained.m` verwendet feste
  Train/Test-Abschnitte, rechnet jedoch Sekundenpositionen mit
  `a=length(csi)/814` auf Paketindizes um. Das setzt für die Grenzzuordnung
  eine gleichmäßige Paketverteilung voraus; für native Δt kritisch prüfen.
  Anschließend nichtüberlappende50er-Paketblöcke mit Randverwerfung.
- Train/Val-CSV zieht zufällig80/20 pro Fenster, **ohne gesetzten RNG-Seed**
  im geprüften Erzeugungsskript. Exakter Autoren-Split noch nicht gesichert.
- Code-Default für Fenstererzeugung nennt Classroom/Office, Paper zusätzlich
  Kitchen. Tatsächlichen Archivinhalt und alle drei Umgebungen abgleichen.
- Öffentlicher Drive-Link liefert reguläre Download-Bestätigungsseite,
  keine bestätigte fehlende Datei. Noch kein ZIP-Inhalt oder Rohpaket geladen.

Urteil: Die veröffentlichte Baseline passt als konkrete Klassifikationsreferenz
besser zur gesuchten Aufgabe als ein nur auf Segmentierung bezogenes Resultat.
Vorläufiger Datenkandidat; Dateizugriff, Zeitprobe und Splitabgleich fehlen noch.

## WISDOM: einfache LSTM-Baseline, aber Paper/Code-Dimensionen unterscheiden sich

- Original: https://github.com/senselab-iitm/wisdom
- Commit `577ca900e4048d7a0b914d763049841d546d9484`.
- Paper/Autorenprojekt: https://sense.cse.iitm.ac.in/wisdom/.
- Original-Workshop-PDF heruntergeladen und gelesen. Fünf Versuchspersonen,
  vier Orte, sechs Klassen: Stehen, Sitzen, Auf-/Hinsetzen, Springen, Gehen,
  leer. Eine Abwesenheitsklasse unter sechs Klassen, keine fünf separaten
  Abwesend-Ausgabepositionen wie bei WiMANS.
- Code `train_rnn_models.py`: BatchNorm → ein/mehrere LSTM → Dense6,
  neun Größen, Batch8, bis100 Epochen, EarlyStopping nach Val-Loss mit
  Wiederherstellung bester Gewichte, anschließend eigenständige Testauswertung.
- Originalparser liest komplexe Paketwerte und `local_timestamp`.
  Öffentliche Original-Metadaten `esp_col_desp.md` tatsächlich heruntergeladen:
  lokale Empfangszeit in µs, dokumentierte Präzisionsbedingung bezüglich
  Modem-/Light-Sleep; `rel_timestamp` ist die Systemzeit beim Drucken.
- Direkte Amplituden, kein Zeit-Resampling im geprüften Pfad.
  Zeitwerte werden bislang nicht als Modellinput weitergereicht, könnten aber
  zusammen mit genau denselben Paketindizes behalten werden.
- Nichtüberlappende Fenster, danach zufällig81/9/10 Train/Val/Test mit
  random_state1. Gleiche längere Aufnahme kann in allen drei Mengen vorkommen;
  keine behauptete Generalisierung auf unbekannte Personen/Aufnahmen.
- **Konkrete offene Differenz:** Workshop-Paper100×48 und ungefähr95%
  Sättigungsaccuracy; Code50×50 (50er-Fenster, Auswahl von50 Unterträgern).
  Code verwendet außerdem drei der vier Orte in der expliziten Dateiliste.
  Keine pauschale Zusage, die95% mit diesen Defaults zu reproduzieren.
- Drive-Ordner für HAR und Indoor/Outdoor aktuell erreichbar; beide Original-
  Readmes und Listen gespeichert. Noch keine vollständige Rohaufnahme geprüft,
  öffentliche Personen-/Wiederholungszuordnung in diesen Readmes nicht erklärt.

Urteil: Direkter Zeitsequenzpfad und LSTM vorhanden. Nachrangig zu SiMWiSense,
solange passende Daten-/Modellrevision und Paperreferenz nicht geklärt sind.

## UT-HAR Original: wichtige Zeitstempel-Falle bestätigt

- Original: https://github.com/ermongroup/Wifi_Activity_Recognition
- Commit `78bd0769f8398b1300c083aad15053eaa435e935`.
- `Activity_datfile_to_csvfile.m` liest zunächst echte `timestamp_low`/1e6.
- `interp_filename_change_for_input_3.m` erzeugt aber ein Raster
  `time1:0.001:time2` und füllt fehlende Messungen mit `interp1(...,'previous')`.
  Die so erzeugten `input_*.csv` enthalten deshalb Zeitpunkte des neu erzeugten
  Rasters; Zeitspalte ist kein Nachweis unveränderter Originalpakete.
- Öffentlicher Konverter erzeugt1000er-Fenster mit Schritt200 (80%Überlappung).
  Trainingscode mischt Fenster pro Klasse und verteilt sie in zehn Folds;
  keine Trennung nach ursprünglicher Aufnahme im Fold-Code. Dadurch können
  stark überlappende Fenster in verschiedenen Teilmengen landen.
- Original-Drive-Datei beim direkten öffentlichen Downloadtest HTTP404.
  Keine Behauptung, dass weltweit keine andere Rohdatenquelle existiert.

Urteil: Nicht aus der README-Zeitspalte als geeignete native Rohdatenbasis
ableiten. Dafür wären die ursprünglichen DATs und ihre Zuordnung nötig.

## WiAR + HAR_rsc2026: Code vorhanden, Referenzprotokoll problematisch

- Paper: https://pubs.rsc.org/en/content/articlehtml/2026/dd/d6dd00077k
- Autorencode: https://github.com/Aashikshahriar/HAR_rsc
- Commit `e0a6a4f40d03fbbce92d254277a7a076734600c6`.
- Neue CNN-Temporal-Attention-Referenz, somit nicht mehr allein wegen fehlendem
  offiziellem RNN zurückzustellen. Trotzdem konkrete Protokollprobleme:
  `load_dataset` erzeugt überlappende Fenster und verrauschte Kopien **vor**
  dem zufälligen80/20-Split; Original und Ableitung können auf beiden Seiten
  liegen. `train.py` verwendet die20%-Menge für EarlyStopping/Checkpointwahl.
  `evaluate.py` teilt dieselben geladenen Daten erneut; keine unabhängige
  dritte Menge in dieser Kette nachgewiesen.
- WiAR-Distanz-Vorverarbeitung liest vorgefertigte XLS und erzeugt Augmentation
  vor Aufteilung; nicht der geforderte verifizierte native Zeitpfad.
- Original-WiAR-README spricht von zehn erhobenen, aber nur drei dort
  bereitgestellten Personen. Angaben „zehn Personen“ nicht ungeprüft auf einen
  tatsächlich verfügbaren Trainingsbestand übertragen.

## SHARP: nachvollziehbare HAR-Referenz, längere Signalverarbeitung

- Original: https://github.com/francescamen/SHARP
- Commit `2a016cb15c0f2dcb69878e1c5f09ea0dc54dd831`.
- Drei Versuchspersonen, HAR-Klassifikationscode und bereitgestellte Modelle.
- Referenzkette enthält Phasensanitisierung und Dopplerberechnung. Ein LSTM
  direkt über Paketzeiten wäre ein zusätzlicher Versuch; einfacher Austausch
  des Referenz-CNN in einen nativen LSTM-Paketpfad ist dadurch nicht belegt.
  Noch keine ursprüngliche Rohzeitdatei geladen oder Exportkette bestätigt.

## Entscheidung für die weitere Suche

Keine neue Option als vollständig geprüft empfohlen. SiMWiSense ist die
konkreteste nächste Rohdatenprobe mit einer expliziten HAR-Baseline; WiFall
bleibt der bereits tatsächlich auf Rohpaketebene geprüfte Kandidat. WISDOM
ist wegen der einfachen LSTM-Struktur interessant, erfordert aber erst
Klärung seiner Paper-/Code-Dimensionen. Keine neuen langen Trainingsläufe.
