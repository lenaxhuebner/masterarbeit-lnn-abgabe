# NTU-Fi HAR: Prüfung der Zeitbasis

Prüfdatum: 16. Oktober 2026. Gegenstand ist das vom offiziellen SenseFi-Repository
verlinkte Archiv `NTU-Fi_HAR.zip`, nicht eine beliebige NTU-Fi-Version.

## Direkt geprüfte Daten

- Quelle: https://drive.google.com/file/d/1DszE7byFzlpyI9gZvmVn51fTr8L1iZaI/view
- Archivgröße: 4.740.430.217 Bytes. Das vollständige ZIP-Inhaltsverzeichnis wurde
  per HTTP-Range gelesen. Das vollständige Archiv wurde nicht heruntergeladen.
- 1.200 MAT-Dateien: je Klasse 156 Trainings- und 44 Testdateien, insgesamt
  936 Training / 264 Test. Klassen: box, circle, clean, fall, run, walk.
- Vier gezielte Stichproben: `train_amp/fall/fall67.mat`,
  `train_amp/walk/walk115.mat`, `test_amp/fall/fall177.mat`,
  `test_amp/walk/walk187.mat` (jeweils unter `NTU-Fi_HAR/`).
- Jede Stichprobe enthält ausschließlich die Nutzvariable `CSIamp`,
  `float64`, Form `(342, 2000)`. Keine Zeitstempel, Abtastrate, ursprünglichen
  Segmentgrenzen, Personenkennungen oder gültigen Sequenzlängen als eigene Felder.
  Diese Feldprüfung gilt nur für die vier Stichproben.
- Alle Werte sind endlich. Keine vollständig nullgefüllten Frames und keine
  exakt identischen benachbarten Frames in diesen vier Dateien. Das beweist
  weder ursprüngliche Regelmäßigkeit noch das Fehlen früherer Interpolation.
- Unkomprimierte Dateien wurden gegen die CRC32 des ZIP-Verzeichnisses geprüft;
  SHA256, Formen und Dateipfade stehen in `release_probe.json`.
- Die temporären Datenproben liegen unter `/tmp/ntufi_samples/`; sie sind kein
  dauerhaftes Datenrelease dieses Projekts. Es wurden keine Trainingsläufe ausgeführt.

## Was Code und Literatur belegen

1. Offizieller Loader:
   https://github.com/xyanchen/WiFi-CSI-Sensing-Benchmark/blob/main/dataset.py
   Er lädt `CSIamp`, standardisiert mit `(x - 42.3199) / 4.9802`, wählt
   `x[:, ::4]` und formt zu `(3, 114, 500)` um. Die Operation wurde auf den vier
   Dateien nachvollzogen. Dieser Loader interpoliert nicht; die Verarbeitung
   vor der Veröffentlichung der MAT-Dateien bleibt damit ungeklärt.
2. EfficientFi, Abschnitt V-A:
   https://arxiv.org/pdf/2204.04138
   Nennt 500 Hz Erfassungsrate und 2.400 HAR-Beispiele. Das ist keine vollständige
   Beschreibung des hier tatsächlich vorliegenden Releases mit 1.200 Beispielen.
3. SenseFi:
   https://arxiv.org/pdf/2207.07859
   Verknüpft NTU-Fi mit EfficientFi und beschreibt die Benchmark-Eingabegröße.
   Die publizierte Fassung beschreibt Segmentierung über einen Schwellwert und
   eine festgelegte Zeitdauer:
   https://www.pure.ed.ac.uk/ws/files/334748124/SenseFi_YANG_DOA06022023_VOR_CC_BY.pdf
   Daraus folgt keine bestätigte physikalische Dauer der konkreten MAT-Dateien.
4. Neuere Arbeit mit demselben Benchmark:
   https://arxiv.org/html/2606.31690v1 (Abschnitt IV-A)
   Nennt ungefähr 1.000 Hz, dieselbe Form `(342, 2000)` und dieselbe
   4-fache zeitliche Auswahl. Verwendet deterministisches und Bernoulli-Sampling
   und eine Zeitachse in Slots. Die Rate widerspricht der einfachen Übernahme
   der 500-Hz-Angabe und löst die Herkunft der Zeitbasis nicht auf.
5. Offizielles Issue zum Umfang 2.400 vs. 1.200:
   https://github.com/xyanchen/WiFi-CSI-Sensing-Benchmark/issues/13
   Beim Abruf keine Kommentare/Antworten. Die Umfangsdifferenz ist damit offen.
6. Autorenaussage zur Reproduktion:
   https://github.com/xyanchen/WiFi-CSI-Sensing-Benchmark/issues/22#issuecomment-2562239652
   Ergebnisse sind Mittelwerte aus drei Läufen; Unterschiede von 1–2 % aufgrund
   anderer Umgebungen werden dort als normal beschrieben. Keine eigene Reproduktion.

## Entscheidung für das Projekt

**Für die inzwischen präzisierte Anforderung unveränderter Paketmessungen ist
das veröffentlichte NTU-Fi-Release nicht freigegeben.** Die Zuordnung jeder
Spalte zu einem ursprünglichen Paket und dessen Aufnahmezeit ist nicht belegt.
Eine künstliche Indexzeitachse ersetzt diesen Herkunftsnachweis nicht.

## Vertiefte Recherche zur Herkunft der 2.000 Punkte

Stand ebenfalls 16. Oktober 2026:

- Das offizielle SenseFi-README bezeichnet den Download als „processed
  datasets“: https://github.com/xyanchen/WiFi-CSI-Sensing-Benchmark#run
  Dieser Begriff allein belegt keine zeitliche Interpolation.
- Die aktuellen vollständigen Git-Dateibäume der offiziellen Repositories
  SenseFi und EfficientFi wurden über die GitHub-API geprüft. Beide enthalten
  Modelle bzw. Loader, aber keinen auffindbaren Export von ursprünglichen
  Aufnahmepaketen zu den hier untersuchten MAT-Dateien. Keine Aussage über
  sämtliche historischen Commits oder unveröffentlichte Programme.
- Der offizielle EfficientFi-Loader enthält zusätzlich zur 4-fachen Auswahl
  eine lineare Ersetzung unendlicher Amplitudenwerte:
  `inf_helper` nutzt `np.isinf`; `y[inf] = np.interp(...)` ersetzt diese Werte
  anhand der Indizes gültiger Nachbarn. Fundstellen: Zeilen 14–15, 35–39,
  52–56, 69–73; Auswahl auf 500 Punkte in Zeilen 79–80.
  https://github.com/NTU-AIoT-Lab/EfficientFi/blob/main/main.py
  Dies ist eine Reparatur einzelner Werte, kein Nachweis einer Streckung auf
  2.000 Punkte. Der Loader erwartet bereits `(342, 2000)`; die Herkunft dieser
  Länge bleibt offen. Es ist nicht nachgewiesen, dass der SenseFi-Export diesen
  Reparaturschritt durchlaufen hat. Die vier geprüften Exportdateien sind endlich.
- EfficientFi sagt, es werde kein Denoising eingesetzt. Das belegt nicht das
  Fehlen von Interpolation oder anderen zeitlichen Exportoperationen; der
  veröffentlichte Code enthält ausdrücklich die genannte Wertersetzung.
- WhoFi, Abschnitt 4.1, beschreibt für **Human-ID**, nicht HAR, 2.000 Pakete
  je Sample und bestätigt, dass nur extrahierte Amplituden zugänglich sind:
  https://arxiv.org/html/2507.12869v2
  Das ist ein Indiz für eine paketbezogene Interpretation des Formats, aber
  kein unabhängiger Herkunftsnachweis der HAR-MAT-Dateien oder ihrer Zeiten.

Ergebnis: Keine belastbare Bestätigung gefunden, dass die 2.000 HAR-Spalten
unverändert aufeinanderfolgende Aufnahmezeitpunkte repräsentieren. Ebenso kein
Beweis gefunden, dass sie insgesamt auf ein neues Raster interpoliert wurden.
Es sind Messwerte mit einer Sequenzachse, keine veröffentlichten Zeitstempel.
Der offene Punkt wäre durch ursprüngliche Paketdateien samt Exportcode oder
eine eindeutige Autorenauskunft zur Segmentierung, festen Länge, Paketverlusten
und Zeitbasis zu klären. Es wurden keine Autoren kontaktiert.
