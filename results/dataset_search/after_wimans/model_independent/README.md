# Vergleich mit frei wählbarer Modellarchitektur

**Aktualisierung nach DeepSeg:** DeepSeg nicht weiterverfolgt,
Trainingsprozesse gestoppt und Datensätze gelöscht. Auch 3DO bleibt ausgeschlossen.
Die folgende Tabelle dokumentiert die frühere Gegenprüfung. Aktuelle neue
Suche: [SiMWiSense, WISDOM und weitere Gegenprüfungen](../round3/README.md).

Stand 19. Oktober 2026. **Auswahlkriterien:** Das veröffentlichte
Ausgangsexperiment kann CNN oder Transformer verwenden; darauf aufbauend
werden eine eigene LSTM-Referenz und ein CfC-Vergleich untersucht. Rohdaten,
ursprünglicher Zeitbezug und nachvollziehbares Ausgangsexperiment bleiben
Voraussetzungen. Frühere Ablehnungen allein wegen fehlender RNN-Referenz
sind damit überholt. WiFall bleibt Kandidat. Kein Training gestartet.

## Ergebnis der vertieften Gegenprüfung

| Option | Aktueller Vorteil gegenüber WiFall | Wesentliche Grenze | Status |
|---|---|---|---|
| 3DO + WiFlexFormer | einfacher Transformer, explizite Aufnahme-/Tages-Splits, direkte Amplitudenfenster | nur ein Proband, drei Aktivitäten; kleinere Code/Paper-Abweichungen | ausgeschlossen: mehrere Versuchspersonen erforderlich |
| DeepSeg + Original-CNN | zehn Aktivitäten, fünf Personen; Roh-DAT und manuelle Grenzen | MATLAB + TF1.8, Filter/Decimation, komplexe Segmentierung | stärkere HAR-Breite; Reproduktion aufwendiger |
| Widar3-G6D + DATTA | viele Personen/Räume, native CSI statt BVP möglich | Gesten, ca. 29 GB komprimierte Rohdaten; Domain-Adaptation | geeignet für größere spätere Studie |
| ReWiS | mehrere Räume und Empfänger, Roh-PCAP angeboten | Few-shot mit gelabeltem Ziel-Support; Raw→Formatted nicht vollständig belegt | nachrangig |
| OPERAnet | kontinuierliche Daten, mehrere Personen, dokumentierte Paketzeiten | offizieller gefundener GitHub-Code extrahiert Daten, kein vollständiges Baseline-Training | Daten interessant, Reproduktionskette offen |

**3DO ist ausgeschlossen**, weil nur eine Person
aufgenommen wurde. WiFall bleibt Kandidat. DeepSeg bietet fünf Personen und
balancierte Aktivitäten; die vertiefte Prüfung steht in [DeepSeg/AUDIT.md](DeepSeg/AUDIT.md).
Die Raw→MAT-Kette ist für eine vollständige Datei numerisch bestätigt; Split
und Evaluationslogik verhindern weiterhin eine Zusage exakter Paper-Reproduktion.
Große neue Trainingsreihen sind noch nicht gestartet.

## 3DO / WiFlexFormer – neue direkte Daten- und Modellprobe

- Datensatz: https://zenodo.org/records/10925351
- Paper: https://arxiv.org/html/2411.04224v1
- Code: https://github.com/StrohmayerJ/WiFlexFormer
- Commit `71b20bb39ce3b35a17e0f0e66274141ff9e31a0b`.
- ZIP: 435.217.412 Byte. Nur Archivindex, zwei CSVs und die zugehörigen
  NPY-Caches per HTTP Range geladen, kein vollständiger Archivdownload.
- `3DO/zip_entries.json`: 51 annotierte CSVs, davon 42 Aktivitätsaufnahmen
  und neun Hintergrundaufnahmen laut Ablage/Dokumentation.

Eine Person, drei Aktivitäten (Gehen, Sitzen, Liegen), drei Tage, durch eine
Wand erfasste ESP32-CSI. Der öffentliche Benchmark lässt die Hintergrund-
Aufnahmen aus; Abwesenheit dominiert damit nicht mehrere Ausgabepositionen.
Day 1: je Klasse w/s/l-Aufnahmen 1–3 Train, 4 Val, 5 Test.
Day 2 und 3: nur Test gemäß den im Code explizit gelisteten Aufnahmen.
Fenster überlappen innerhalb einer Aufnahme sehr stark (Schrittweite ein
Paket), werden aber nicht zufällig zwischen Train/Val/Test derselben Aufnahme
verteilt. Viele Fenster sind keine entsprechend vielen unabhängigen Versuche.

### Tatsächlich geprüfte Rohaufnahmen

| Datei | Pakete | echte Dauer | Median Δt | max Δt | CSV-/Payloadfehler |
|---|---:|---:|---:|---:|---:|
| d1/w1/csiposreg.csv | 20.641 | 209,798 s | 9,998 ms | 139,986 ms | 0 |
| d2/s1/csiposreg.csv | 33.271 | 335,039 s | 9,998 ms | 80,000 ms | 0 |

Jede Zeile enthält 256 Integer-CSI-Komponenten, `local_timestamp`, `id`,
Klasse und x/y/z. Kein nichtpositiver Zeitabstand nach uint32-Interpretation.
Die zweite Aufnahme speichert den Gerätewert vollständig als negative int32;
Modulo 2^32 rekonstruiert plausible aufsteigende Werte. Das ist keine
Behauptung synchronisierter UTC-Zeit oder unabhängig kalibrierter Präzision.
Die tatsächlichen Aufnahmedauern passen nicht exakt zur pauschalen Angabe
„fünf Minuten“ der Datensatzbeschreibung. `d2/s1` enthält neben Sitzen auch
3.206 Gehen-Pakete; daher **Zeilenlabels verwenden**, nicht nur Ordnernamen.

Die beiden veröffentlichten komplexen NPY-Caches besitzen exakt dieselbe
Zeilenzahl. An je 100 über die Aufnahme verteilten Zeilen stimmen die Werte
exakt mit der Berechnung des offiziellen Loaders aus den CSI-Paketen überein.
Kein Hinweis auf zeitliche Interpolation in dieser geprüften Kette. Keine
Behauptung vollständiger Wertgleichheit des ganzen Datensatzes.

**Vorwärtsprüfung:** originaler `TDODataset` mit ws=351, Cache vorhanden,
liefert `(1,52,351)` und das Zeilenlabel; originaler WiFlexFormer mit
42.911 Parametern liefert auf CPU endliche `(1,3)`-Logits.
PyTorch aus Projektumgebung; fehlende `tqdm`/`einops` nur nach
`/tmp/wiflex_probe_deps` installiert, keine Änderung der Projektumgebung.
Kein Training und keine reproduzierten Accuracy-Zahlen.

### Publiziertes Experiment und noch offene Reproduktion

Paper Tabelle 3, Amplitudenmodus, drei Läufe:
Day 1 **98,41±0,66 %**, Day 2 **85,26±3,56 %**, Day 3 **86,98±2,94 %**.
Training laut Paper 10 Epochen, Batch32, AdamW1e-3, Auswahl nach Val-Loss.
Die Codeaufteilung nach Aufnahmen und Tagen entspricht der Beschreibung.
Die gespeicherte Version bietet eine gepinnte requirements.txt.

Konkrete Abweichungen, vor einem Reproduktionslauf aufzulösen:

1. README-Beispiel verwendet `--nowandb`, der aktuelle Parser kennt nur
   `--log`. Für deaktiviertes Logging also diesen nicht vorhandenen Schalter
   weglassen. Epochendefault ist eins; Paper-10 explizit setzen.
2. Paper nennt einen balancierten Random-Sampler, der geprüfte Trainingscode
   verwendet `shuffle=True` ohne Balancierung. Das kann Resultate beeinflussen;
   exakte Paper-Reproduktion deshalb noch nicht zugesagt.
3. Komplexe CSI werden im offiziellen Loader und in beiden Caches aus
   `x[2*k]` und `x[2*k-1]` gebildet, nicht aus benachbarten Komponenten
   `x[2*k]` und `x[2*k+1]`. Die Interpretation muss mit der ESP32-Payload-
   Reihenfolge geklärt werden. Korrigieren würde den Benchmark verändern.
4. Das Modell verwendet keine Paketzeitfelder. Diese lassen sich jedoch
   passend zum vorhandenen Fenster erhalten und später CfC als Δt zuführen.
   Eine solche Änderung ist ein eigener Vergleich, keine Originalreproduktion.
5. Nur zwei Aufnahmen auf Zeitfehler geprüft, kein Vollaudit. Keine Aussage
   über personenübergreifende Generalisierung, da nur ein Proband.

Nachweise: `3DO/raw_probe.json`, `3DO/loader_model_probe.json` und Rohproben.

## DeepSeg – vertiefte Prüfung abgeschlossen

**Aktualisierung:** [AUDIT.md](DeepSeg/AUDIT.md) enthält die vollständige
Rohaufnahme-/Exportprobe, Prüfung aller fünf Labeldateien, Paper-LSTM-Befund
und Unterschiede der Evaluationsprotokolle. Die folgende frühere Präfixprobe
ist dadurch erweitert, nicht die aktuelle Grenze der Prüfung.


- https://github.com/ChunjingXiao/DeepSeg
- Commit `a0f0d115b427f328280c4df4ae7ed2b6be1bac35`.
- Fünf Personen, zehn Aktivitäten, 1.500 manuell annotierte Aktivitäten
  in 150 längeren Rohaufnahmen laut vorhandener Nutzerdokumentation und
  Originalprojekt; der dort berichtete frühere Vollaudit wurde hier nicht
  erneut ausgeführt. Roh-Drive und Personenablage sind aktuell erreichbar.

**Neue direkte Probe:** erste 25.000.000 Byte von `user1/55_iw_1.dat`,
63.295 vollständige CSI-Records, 67,781 s. `timestamp_low` aus Intel-5300-
Recordheadern: Median1ms, p99≈1,882ms, max106,263ms, keine doppelten oder
rückwärtslaufenden Zeiten. Nur Header geparst, keine volle CSI-Dekodierung
und kein neuer Abgleich mit manuellen Segmentgrenzen. Die Datei ist bewusst
ein begrenzter Präfix, keine vollständige Aufnahme.

Die Probe meldet meist drei RX- und zwei TX-Streams, gelegentlich einen
TX-Stream. Originalcode wählt den ersten TX-Stream und alle drei RXs.
Die vereinfachte Ein-TX-Beschreibung darf daher nicht als vollständige
Rohdatenstruktur übernommen werden.

Nachvollziehbare Originalverarbeitung:

1. skalierte CSI → Amplitude eines TX×3RX×30 Unterträger;
2. kausaler Butterworth-Tiefpass fünfter Ordnung mit normierter Grenzfrequenz0,05;
3. `data_(1:20:end,...)`, also jedes zwanzigste Paket;
4. manuelle Segmentindizes auf dieser reduzierten Folge;
5. Klassifikator erhält 200 Schritte um das Aktivitätszentrum.

Wichtig: veröffentlichte Amplituden sind also **bereits gefiltert**, nicht
nur abs(raw CSI). Originalzeiten in den DATs erlauben eine eigene native
Variante. Indexkette sowie Filter bei simulierten Ausfällen müssen erhalten
oder als eigenes Experiment bewusst geändert werden.

Der originale Klassifikations-Split kombiniert Personen1–5 und nutzt
Wiederholungsdateien mit Suffix1–5 für Training, Suffix6 für Test. Kein LOSO.
Ein separater Validierungsbestand ist in diesem MATLAB-Kombinationsskript
nicht definiert. Original-CNN/Segmentation benötigt TensorFlow1.8 und MATLAB;
volle Segmentierungs-/Feedback-Reproduktion aufwendiger als reine HAR mit
Ground-Truth-Grenzen. WiTeacher ist zusätzlich Domain Adaptation und keine
schlichte source-only-Referenz. Ein eigener LSTM/CfC mit manuellen Grenzen
ist gut begründbar, aber nicht gleichbedeutend mit vollständiger DeepSeg-
Segmentierungsreproduktion.

Nachweis: `DeepSeg/raw_time_probe.json`, Quelltexte und öffentliche Drive-Listings.

## Widar3-G6D / DATTA – direktes Amplituden-Experiment statt Spektrogrammen

- https://github.com/StrohmayerJ/DATTA
- https://arxiv.org/html/2411.13284v1
- Commit `2c65f917437cc847521ad0816ce17b43a208a7e2`.

Dies ist eine neue Bewertung gegenüber RFBoost: Der offizielle Konverter
liest originale Intel-DATs, nimmt 30 Unterträger der ersten Antenne,
wählt jedes zehnte Paket, normalisiert pro Aufnahme, behält120–220 Schritte
und ergänzt Nullen. Keine Zeitinterpolation/STFT in diesem Amplitudenpfad.
`timestamp_low` wird vom Decoder zwar grundsätzlich erschlossen, aber vom
Cache-Schema nicht gespeichert; eine passende Ausgabe müsste ergänzt werden.

Sechs Handgesten, 16 Personen in drei Räumen laut Paper. Training/Val in
zwei Räumen mit sieben Personen, Test in einem weiteren Raum mit neun anderen
Personen. Paper: 58.648 Empfängerbeispiele insgesamt. Mehrere Empfangsdateien
können zu derselben ausgeführten Geste gehören; das sind keine58.648
unabhängigen Bewegungen. Trainings-Validierungsteilung im Code zufällig
auf Empfängerbeispiele (Seed42), nicht nach gemeinsamem Bewegungsereignis.

Publizierte einfache W-Baseline ohne Adaptation und Augmentation:
Accuracy38,69±3,17 %, F1 40,62±2,93 %. Vollständiges DATTA mit Augmentation
und TTA: Accuracy66,92±1,54 %, F1 68,13±1,45 %, je drei Läufe.
Diese unterschiedlichen Methoden dürfen nicht zu einer Referenz vermischt
werden. Öffentliches Standard-Training `trainDAT.py` trainiert DAT mit
4000 Epochen, kein sofort passender Standardaufruf der einfachen W-Baseline.

**Datenzugang geprüft:** offizieller FTP-Aufruf lief in Timeout. Der alternativ
von der offiziellen Widar-Seite verlinkte Tsinghua-Cloud-Zugang funktioniert.
Aktuelle entsprechende Archive heißen nicht mehr CSI_2018....zip:
20181130 ist in drei Benutzergruppen aufgeteilt; mit20181204/09/11 sind
sechs ZIPs mit zusammen **29.357.031.490 Byte** gelistet. Kein großer Download
gestartet, keine neue Widar-Rohprobe in dieser Runde. Endgültige Auswahl muss
Zeitprobe, Archivbestand und Originalsplit-Zahlen erst bestätigen.

## Niedriger priorisierte Optionen

**ReWiS:** Originalcode/README erneut gelesen, Commit
`38fd0f7dd7c1cf0576e047604ac483a837605475`,
https://github.com/niloobah/ReWiS. Vier Klassen (empty/standing/walking/jumping),
drei Umgebungen, Roh-PCAP und vorverarbeitete Frames angeboten. Die
Trainingsskripte lesen MAT-Frames; vollständige Raw→Formatted-Transformation
nicht gefunden. Few-shot-Evaluation verwendet gelabelte Supportbeispiele im
Zielraum. Das ist bei Reproduktion zu erhalten und nicht mit einem Test auf
vollständig unbekannten Zieldaten gleichzusetzen. Weniger direkte Zeitmodell-
Referenz als die Amplitudenpfade von 3DO und DATTA.

**OPERAnet:** https://pmc.ncbi.nlm.nih.gov/articles/PMC9349197/ und
https://github.com/RogetK/ODDET, Commit
`229e75d77ae7b7a7459cdbb5513b474421c5a16f`. Mehrere Personen und tägliche
Aktivitäten mit dokumentierten Paketzeiten bleiben interessant. Die im
Originalpaper verlinkte GitHub-Software ist jedoch ein Datenextraktor;
Baum enthält `oddet.py`, Parser und UWB-Beispielkonfiguration, kein vollständiges
CNN-Baseline-Training. Nach Wegfall der RNN-Forderung weiterhin offene
Experiment-Reproduktionskette. RF-CRATEs OPERAnet-Konfigurationen sind UWB,
kein WiFi-Nachweis. Kein neues großes Rohdatenarchiv geladen.

**Wi6CSI:** vorhandene Prüfung bleibt gültig: Roh-.csi undMAT angekündigt,
aber CWT/Filter und angenommene800Hz, synthetische Zeitachse, ca.1,5TB
Gesamtumfang. Eigene LSTM-Referenz möglich, für native Δt deutlich mehr
Vorverarbeitung umzubauen als bei3DO. **ESP-Fi-HAR/NTU-Fi:** fehlender
Originalzeit-/Export-Nachweis bleibt durch die Modellfreigabe unverändert.
