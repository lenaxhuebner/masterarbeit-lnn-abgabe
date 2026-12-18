# DeepSeg: vertiefte Daten- und Reproduktionsprüfung

**Nachtrag:** Auf anschließenden Nutzerauftrag wurden alle 150 Amplituden-
dateien und fünf Labels heruntergeladen und ein vollständiger CNN-Lauf
gestartet. Zustandsmodell folgt in der Queue. Aktueller Laufstand und
Kompatibilitätsänderungen: [Reproduktionslauf](../../../../deepseg/README.md).
Die folgenden Aussagen „kein Training“ beschreiben den ursprünglichen Auditstand.

Stand: 19. Oktober 2026. Kein Training gestartet. Originalcode unverändert
unter Commit `a0f0d115b427f328280c4df4ae7ed2b6be1bac35` untersucht.

## Urteil

Die Daten erfüllen die Anforderungen an mehrere Versuchspersonen, balancierte
HAR-Klassen, zugängliche Rohpakete und ursprüngliche Paketzeiten. Eine komplette
Rohaufnahme wurde dekodiert und ihre veröffentlichte Amplitudendatei praktisch
numerisch identisch rekonstruiert. Das ist ein konkreter Nachweis der zeitlichen
Indexkette für diese Aufnahme, kein Vollaudit aller 150 Dateien.

Eine vollständige Reproduktion der Paper-Ergebnisse ist weiterhin nicht
gesichert: Code und Paper unterscheiden sich beim Split; die Evaluationslogik
hat zusätzliche Besonderheiten; eine Implementierung des publizierten LSTM-
Versuchs wurde in den geprüften Quellen nicht gefunden. Das Original-CNN ist
vorhanden. Eine eigene LSTM/CfC-Studie auf den manuell markierten Aktivitäten
ist möglich, aber von der vollständigen DeepSeg-Segmentierung zu unterscheiden.

Mehrere Personen bedeutet hier fünf Versuchspersonen mit einzelnen
Aktivitätsausführungen, keine gleichzeitige Mehrpersonen-HAR.

## Tatsächlich geprüfte Daten

Alle fünf offiziellen `user*ManualSegment.csv` unter `probe/` heruntergeladen:

| Umfang | Gesamt | Je Person | Je Klasse |
|---|---:|---:|---:|
| Rohaufnahmen laut Labelzuordnung | 150 | 30 | — |
| annotierte Aktivitäten | 1500 | 300 | 150 |
| Training nach MATLAB-Split | 1250 | 250 | 125 |
| Test nach MATLAB-Split | 250 | 50 | 25 |

Jede Person hat 30 Beispiele je Klasse. Jede Aufnahme enthält zehn markierte
Ausführungen: fünf einer gröberen und fünf einer feineren Aktivität, mit Pausen.
Ein Aktivitätsfenster erhält genau ein Klassenlabel. Die zehn Klassen sind
Boxen, Handschwingen, Aufheben, Handheben, Laufen, Schieben, Kniebeugen,
O-Zeichnen, Gehen und X-Zeichnen. Es gibt keine Abwesend-Ausgabepositionen wie
im früheren WiMANS-Versuch. Nachweis: `probe/labels_audit.json`.

## Vollständige Rohdaten- und Exportprobe

Datei: `user1/55_iw_1.dat`, 49.410.115 Byte,
SHA256 `3faffbc1812ad9c005d6a98c36fa77e9a0ed12d35f6b38b92a2889e136bcae3a`.
Dekodierung mit csiread 1.4.1, nur temporär unter `/tmp/deepseg_probe_deps`
installiert; Projektumgebung nicht verändert.

- 125.093 CSI-Pakete, 130,340618 Sekunden zwischen erstem und letztem Paket.
- Decoderpuffer `(125093, 30, 3, 2)` für Zeit, Unterträger, RX, TX;
  Paketheader melden teils einen, meist zwei TX-Streams. Klassifikationspfad
  verwendet nur den ersten TX-Stream und alle drei RX-Antennen.
- Originalfeld `timestamp_low`, relative Gerätezeit in Mikrosekunden;
  keine UTC-Zeit oder unabhängige Kalibrierung behauptet.
- Median Δt 1,000 ms; p99 1,81609 ms; Maximum 106,263 ms;
  keine nichtpositiven Abstände in dieser vollständigen Aufnahme.
- Lücken belegen vorhandene zeitliche Unregelmäßigkeit. Ihre Ursache und die
  Zahl verlorener Sendepakete sind daraus allein nicht eindeutig bestimmbar.

Die passende offizielle Datei `55user1_iw_1.mat` wurde ebenfalls geladen.
Rekonstruktionskette gemäß Original-MATLAB:

1. skalierte komplexe CSI → Betrag des ersten TX-Streams, 30×3 Kanäle;
2. kausaler Butterworth-Tiefpass, Ordnung 5, normierte Grenzfrequenz 0,05;
3. Auswahl der Rohpaketindizes 0, 20, 40, …, keine Zeitinterpolation.

Ergebnis und Originalexport haben beide `(6255,30,3)`. Über das gesamte Array
beträgt die maximale absolute Abweichung `7,53e-10` (aufgerundet), der relative
L2-Fehler `1,66e-11`, Korrelation 1,0. Diese Genauigkeit stützt die unveränderte
Indexzuordnung für die geprüfte Datei. Die MAT-Datei selbst enthält keine
Paketzeiten und ist bereits gefiltert und dezimiert, also kein Rohdatenersatz.
Nachweise: `probe/full_raw_probe.json`, `probe/raw_to_mat_probe.json`.

## Zeit- und Fensterzuordnung

Ein manuell markierter, MATLAB-einsbasierter Index k gehört zum nullbasierten
Rohpaket `20*(k-1)`. Dessen Gerätezeit kann direkt übernommen werden. Für eine
native Variante lassen sich alle Rohpakete zwischen den beiden Labelgrenzen
verwenden; die manuelle Grenzauflösung bleibt die der reduzierten Folge.

Original-HAR-Extraktion: Mittelpunkt `floor((start+end)/2)`, dann 200 Schritte
von `Mitte-99` bis `Mitte+100`. Es handelt sich nicht stets um die komplette
Aktivität: kürzere Aktivitäten erhalten Pausenkontext, längere werden gekürzt.
Die zehn Originalfenster der Probe dauern tatsächlich 4,006–4,145 Sekunden
zwischen erstem und letztem enthaltenem Paket. Die reduzierte Folge ist nicht
exakt regelmäßig: Median Δt 20,149 ms, Maximum 122,643 ms.

Für einen späteren Ausfallversuch müssen Paketindizes und Zeitwerte gemeinsam
ausgedünnt werden. Δt aus behaltenen Originalzeiten neu berechnen, nicht auf
eins zurücksetzen. Ob Filter vor oder nach simuliertem Verlust läuft, muss
explizit festgelegt werden: Filterung vor dem Entfernen nutzt Informationen
aus später entfernten Paketen und bildet somit einen anderen Versuch ab.

## Reproduktion: konkrete Unterschiede und Grenzen

1. **Split:** Paper Abschnitt V.A nennt 80/20 (=1200/300) und fünffache
   Kreuzvalidierung im Training. `a2_ExtractActivitySampleCombine.m` kombiniert
   dagegen Wiederholungsdateien 1–5 zu Training und 6 zu Test (=1250/250).
   Ganze Aufnahmen bleiben getrennt; dieselben fünf Personen sind auf beiden
   Seiten enthalten. Kein Test auf unbekannten Personen und kein expliziter
   Validierungsbestand im geprüften Klassifikationstraining.
2. **Normalisierung:** `loadData` passt Min/Max separat an den kompletten
   Trainings- und Testbestand an. Für einen kontrollierten eigenen Vergleich
   Trainingsstatistiken auch auf Val/Test anwenden; dies ist eine dokumentierte
   Abweichung vom Originalcode, nicht stillschweigend eine exakte Reproduktion.
3. **Testauswertung:** ganzzahlige Batchanzahl bei Batch16; bei 250 Testfällen
   werden nur 240 ausgewertet. Testdaten werden vorher mit Seed gemischt.
   Der Code verfolgt das beste Testergebnis über Epochen, ohne separates
   Validierungsset. F1 wird pro Batch berechnet und anschließend gemittelt,
   nicht einmal über alle Testvorhersagen. Eigene Ergebniszahlen daher mit
   klarer Definition und unabhängiger Modellauswahl berichten.
4. **Lernrate:** Python-Default 0,009; veröffentlichte BAT setzt ausdrücklich
   0,006 und stimmt damit mit dem Paper überein. Dies ist bei Nutzung der BAT
   kein verbleibender Hyperparameterwiderspruch.
5. **Modell:** offizieller CNN-Pfad vorhanden; ursprüngliche Umgebung Python3.5,
   TensorFlow1.8, MATLAB2018a. Nicht unverändert in der aktuellen Python3.14-
   Projektumgebung ausführbar. Isolation/Portierung nötig, bisher kein
   Modelltraining oder numerischer Forward-Vergleich ausgeführt.
6. **Paper-LSTM:** Abschnitt V.C/Fig.7 nennt drei LSTM-Schichten plus eine
   Dense-Schicht, mit und ohne DeepSeg-Feedback. Der Text berichtet für gemischte
   Aktivitäten ungefähr drei Prozentpunkte Vorteil durch Feedback. Keine
   exakten Balkenwerte daraus erfunden; passende LSTM-Implementierung im
   untersuchten offiziellen Quellbestand nicht gefunden.
7. **Aufgabe:** DeepSeg enthält Zustands-CNN, automatische Grenzfindung,
   Aktivitätsklassifikator und gemeinsames Feedbacktraining. Klassifikation
   manuell ausgeschnittener 200er-Fenster ist nur ein Teilversuch und darf
   nicht als Reproduktion des vollständigen Systems bezeichnet werden.

## Sinnvoller nächster Schritt

DeepSeg als Datenkandidat beibehalten. Vor einem großen Download/Training den
gewünschten Referenzversuch festhalten: separater Originalcode-Split zur
Nachbildung des öffentlichen CNN-Pfads versus eigener LSTM/CfC-Vergleich mit
unabhängigem Val-Split und vollständiger Testauswertung. Bei strikter Forderung
nach den exakten Paper-Zahlen bleiben der 80/20-Split und die konkrete
LSTM-Konfiguration offen; der geprüfte Code löst diese Fragen nicht auf.

## Primärquellen

- Repository: https://github.com/ChunjingXiao/DeepSeg
- Paper: https://doi.org/10.1109/JIOT.2020.3033173
- Autoren-PDF: https://github.com/ChunjingXiao/DeepSeg/blob/a0f0d115b427f328280c4df4ae7ed2b6be1bac35/DeepSeg_JIoT_Online.pdf
- Rohdaten, Amplituden und Labels: die drei offiziellen Google-Drive-Links
  in der gepinnten `README.md`; lokale Listings und Proben daneben erhalten.
