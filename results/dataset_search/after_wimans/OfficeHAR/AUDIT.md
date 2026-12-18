# HomeHAR / OfficeHAR – vertiefte Prüfung vom 19. Oktober 2026

## Ergebnis nach vollständiger Prüfung

**Rohdaten verfügbar; vollständige unveränderte Paper-Reproduktion derzeit
nicht abgesichert.** Eigene kontrollierte Zeitstudien wären nach einer
dokumentierten Bereinigung möglich. Kein vorbehaltlos geeigneter
Hauptbenchmark für das strenge Ziel „offizielles LSTM reproduzieren,
nur durch CfC ersetzen“.

Alle **28 CSV-Dateien** der fixierten HomeHAR-Revision wurden vollständig
gestreamt: **2.528.046.870 Byte**. Alle SHA256-Werte stimmen mit den
Hugging-Face-LFS-Metadaten überein. Keine Netzwerkfehler oder identischen
vollständigen Dateien; partielle Überlappungen sind dadurch nicht ausgeschlossen.
Große Rohdateien wurden nicht dauerhaft gespeichert.
Der lokale Ausschnitt `eat_1_prefix.csv` endet an einer Byte-Grenze mitten
in einer Zeile. Die folgenden Kennzahlen stammen aus der Prüfung der
vollständigen Streams.

| Sitzung | Dateien | lesbare CSI-Zeilen | beschädigte Zeilen | Dauer |
|---|---:|---:|---:|---:|
| data1, Train | 7 | 1.378.417 | 178 | 115,25 min |
| data2, Train | 7 | 1.337.435 | 363 | 116,61 min |
| data3, Test | 14 | 2.708.432 | 5.524 | 233,24 min |
| gesamt | 28 | 5.424.284 | 6.065 | 465,10 min |

„Lesbar“ bedeutet eine physische CSV-Zeile mit 15 Feldern, numerischem
Zeitfeld und 128 Integer-CSI-Komponenten, nicht vollständige Plausibilität
aller Metadaten. Beschädigte Zeilen: ca. **0,112 %**. Dauer anhand erster und
letzter lesbarer Zeit je Datei. Die Datenkarte nennt ca. 2,7 Mio. Pakete für
den Gesamtbestand; gezählt wurden ca. 5,42 Mio., etwa doppelt so viele.

**Zeitbefunde:** Median der Abstände je Datei **4–6 ms**. Acht Dateien
enthalten insgesamt **112 rückwärtslaufende Übergänge** zwischen zunächst
syntaktisch lesbaren Zeilen. Eine zweite Prüfung dieser acht Dateien
verwirft zusätzlich **108 Zeilen mit inkonsistenten Paketköpfen**, überwiegend
Zeitwerten außerhalb uint32. Beispiel `data2/sleep2.csv`, physische Zeile
57282: `seq=300767955`, aber `local_timestamp=300767955875473`.
Nach dieser vorsichtigen Headerprüfung bleiben **vier negative Übergänge**
in `data3/sleep_2.csv` und `data3/work_2.csv`, noch nicht geklärt.
Unrealistisch große „Lücken“ dürfen nicht als echte Abtastintervalle gelten.
Es wurde keine automatisch bereinigte Zeitfolge erzeugt.

Der Aufnahmecode schreibt empfangene Zeilen unverändert. Zusammen mit den
Rohwerten und dem dokumentierten Gerätezeitfeld spricht das für gespeicherte
Messzeiten statt nachträglich gleichmäßig erzeugter Schritte. Unabhängig
geprüfte Firmware fehlt; Zeitpräzision unbestätigt. `seq` ist in den normalen
Daten eine Kopie der Zeit, kein unabhängiger Paketfolgezähler. Eine exakte
native Paketverlustquote ist daraus nicht bestimmbar. Sitzungsmonate stammen
aus der Autorendokumentation, nicht aus UTC-Zeitstempeln in den CSVs.

## Praktische Codeprüfung

**Zeitzuordnung tatsächlich fehlerhaft:** CSV-/CSI-Parsing aus
`CSI_Loader.process` an der vollständigen Datei `data1/drink.csv` mit pandas
**3.0.3** nachgebildet. `pd.read_csv(..., on_bad_lines='skip')` liefert
210.037 Zeilen, davon fünf ohne parsebaren CSI-Payload. Danach verwendet
der Code die ersten N Zeitstempel statt der Zeitstempel der gültigen Zeilen.
**158.538 CSI-Zeilen erhalten einen anderen Zeitstempel als den ihrer
CSV-Zeile.** Differenzen sind unterschiedlich groß und umfassen auch schon
beschädigte numerische Zeitwerte. Der Test gilt für diese pandas-Version
und Aufnahme; der Effekt in der damaligen Autorenumgebung bleibt offen.
CSV-Quote-Fehler können außerdem intakte physische Folgezeilen verschlucken.
Strikter zeilenweiser Audit und pandas liefern daher verschiedene Zeilenzahlen.

**Fehlender Pfad mit großer Nebenwirkung:** Metadaten nennen
`data2/sleep_1.csv`, vorhanden ist `data2/sleep2.csv`. Der Loader überspringt
Dateifehler, dann begrenzt er alle Trainingsklassen auf die kleinste Klasse.
Für L=2000 anhand der Originalzeiten geschätzt:

- unveränderte Metadaten: 68 Fenster je Klasse, **476** Trainingsfenster;
- korrigierter Pfad: 142 Fenster je Klasse, **994** Trainingsfenster;
- Test: **1.036** Fenster, 148 je Klasse.

Dies sind Rechenabschätzungen, keine ausgeführten vollständigen
Preprocessing-Ergebnisse. Eine kleine Pfadkorrektur verändert also den
Trainingsumfang deutlich. Welche Fassung dem Paper-Ergebnis zugrunde lag,
ist mit den veröffentlichten Dateien nicht eindeutig nachweisbar.

**Modell ausführbar:** Unveränderte CNN-BiLSTM-Klasse auf CPU mit PyTorch
2.12.1 getestet, `small/noBN`, L=2000, 52 Eingänge, 7 Klassen. Zwei
Nullfenster liefern endliche Logits `(2,7)`. Insgesamt 93.927 Parameter,
davon 66.560 im LSTM. Nur Vorwärtsdurchlauf, kein Training.

**Ergebniszuordnung:** Tabelle IV des Autoren-PDFs nennt 52,5 % für
HomeHAR/CNN-LSTM bei W=200, L=2000. Per-Seed-CSV: Accuracy **0,5251**,
Macro-F1 **0,4452**, **nur Seed 42**. Kein Nachweis mehrerer Seeds.
Die beste Fensterlänge wird nach Testaccuracy gewählt; getrennte Validierung
dieser Auswahl fehlt. Das Training nutzt feste Epochen, keine Auswahl des
besten Test-Checkpoints. Ein vollständiger eingefrorener Software-/Run-Manifest
mit eindeutig zugehörigem Datenbestand fehlt. Keine Ergebnisreproduktion
durch uns; keine unabhängig bestätigte Verlagsfassung außerhalb Autoren-PDF.

## Konsequenz für LSTM gegen CfC

Originalpipeline: **Resampling 150 Hz → gleitende Varianz → nicht
überlappende Fenster → zwei Conv1D/MaxPool-Blöcke → BiLSTM → zeitliches
Mittel → Klassifikation**. L=2000 entspricht 13,33 s, W=200 entspricht
1,33 s. Nach Pooling sieht das LSTM 500 Merkmalsvektoren. CfC-Austausch
technisch möglich; Zeitabstände nach Pooling müssen definiert werden.
Native CSI-Paketfolgen mit echten Δt wären ein separates Experiment.

Sieben Labels mit einer gemeinsamen Klasse `empty`, keine mehrfach gezählten
Abwesenheitsplätze wie bei WiMANS. Bei gleich häufigen Testklassen ergibt
„immer empty“ 14,3 %. 52,5 % lassen sich dann nicht allein durch Abwesenheit
erklären. Eigene Confusion-Matrix-Auswertung fehlt. Teilnehmerzahl und
personenübergreifender Split sind nicht ausreichend dokumentiert. Viele
Fenster aus wenigen langen Klassenaufnahmen sind keine entsprechend große
Zahl unabhängiger Wiederholungen.

Empfehlung: **keinen langen Reproduktionslauf starten**. Original-Datenzuordnung,
Parser-Verhalten und Zeitbereinigung müssten zuerst verbindlich festgelegt
werden. Eigene Korrekturen ergeben einen angepassten Benchmark, dessen Zahlen
nicht als exakte Paper-Reproduktion ausgegeben werden dürfen.

Nachweise: `full_audit.json`, `full_audit.log`, `time_header_followup.json`,
`official_csv_parser_probe.json`, `model_forward_probe.json`,
`window_count_estimates.json`. Audit-Code: `audit_full_homehar.py`,
`audit_time_headers.py`. Die folgende Vorprüfung bleibt als Kontext;
die vollständigen Befunde oben haben Vorrang.

---

## Frühere Vorprüfung

Quellen:
- Code: https://github.com/gadm21/WifiSensingESP32HAR
- Autoren-PDF: https://gadm21.github.io/WifiSensingESP32HAR/IEEE_2026__wifi_sensing_.pdf
- Home: https://huggingface.co/datasets/gadgadgad/HomeHAR
- Office: https://huggingface.co/datasets/gadgadgad/OfficeHAR

Codecommit: `17842b883e1655c5fd7268c6d6b6de5160b56ad9`.
Datensatzrevisionen stehen in `home_probe.json` und `probe.json`.
Nur kleine Quelltexte, Metadaten und zwei je 2 MiB große Dateianfänge geladen.
Kein Training, keine vollständige Datenvalidierung. Keine Bestätigung des
Publikationsstatus außerhalb des auf der Autorenseite verfügbaren PDFs.

## Tatsächlich geprüfte Rohdaten

CSV hat 15 Felder, darunter `local_timestamp` und 128 Integer-CSI-Komponenten.
Code und PDF verwenden Paare **imaginary, real**; die Dataset Cards bezeichnen
sie abweichend als I/Q. Amplitude ist davon unberührt, Phase nicht.
Der Aufnahmeclient `src/live/collect_csi.py` schreibt empfangene CSI_DATA-Zeilen
unverändert auf Platte. Er berechnet keine Ersatzzeitstempel. Geräteseitige
Firmware und Zeitstempelgenauigkeit wurden nicht unabhängig geprüft.

| Dateianfang | gültige Pakete | Dauer | Median Δt | p99 Δt | max Δt |
|---|---:|---:|---:|---:|---:|
| Home data1/drink.csv | 4667 | 22,776 s | 4,000 ms | 12,000 ms | 50,001 ms |
| Office eat_1.csv | 4488 | 22,774 s | 4,063 ms | 12,877 ms | 54,001 ms |

Einheit Mikrosekunden laut Autoren. Beide Ausschnitte ohne rückwärtslaufende
oder gleiche Zeitstempel, alle vollständigen Zeilen mit 128 Komponenten.
Nicht auf den ganzen Datensatz verallgemeinern. Lücken beweisen für sich
allein keinen Paketverlust, da ein unabhängiger Paketfolgezähler fehlt.

## Experiment und Eignung

HomeHAR: sieben Labels `drink/eat/empty/sleep/smoke/watch/work`;
14 Trainingsdateien aus zwei Sitzungen, 14 Testdateien aus einer späteren
Sitzung laut öffentlichen Metadaten. Zeitlicher Abstand laut Autoren ca.
3,5 Monate. Keine belegte personenübergreifende Evaluation. Das Paper nennt
teils andere Klassennamen als die Datenkarte; konkrete Labels aus Metadaten.

OfficeHAR: vier Klassen, eine Datei je Klasse; erste 80 % der Fenster
Training, letzte 20 % Test. Somit kein Test auf unabhängigen Aufnahmen.

Offizieller `CnnLstmClassifier` in `src/train/dl.py`: Conv1D, Pooling,
BiLSTM, zeitliches Mittel, Klassifikationskopf. Das Paper arbeitet mit
Resampling auf 150 Hz und gleitender Varianz, nicht direkt mit Rohpaketen.
Tabelle IV: HomeHAR CNN-LSTM 52,5 % (W=200, L=2000), OfficeHAR 93,3 %
(W=200, L=500). Öffentliche Ergebnis-CSV dazu 0,5251 bzw. 0,9328,
je **ein Seed**. Niedrigere HomeHAR-Zahl gehört zu einem anderen Testprotokoll;
kein ungeklärter Widerspruch zum Office-Ergebnis.

Für eine genaue Paper-Reproduktion muss die ursprüngliche Vorverarbeitung
zunächst erhalten bleiben. Ein Versuch mit Rohpaketen, erhaltenem Δt und
synthetischem Paketverlust wäre anschließend ein separates Experiment.
CNN-Pooling muss dabei für den CfC-Zeitbezug explizit berücksichtigt werden.

## Konkrete offene Punkte

1. Home-Metadaten nennen `data2/sleep_1.csv`, tatsächlich gelistet ist
   `data2/sleep2.csv`. Loader fängt Datei-Ausnahmen und überspringt sie.
   Unkorrigiertes Starten könnte deshalb eine Klasse teilweise verlieren;
   Original-Ergebnisdatenbestand muss vor Reproduktion geklärt werden.
2. Loader verwirft fehlerhafte CSI-Zeilen, verwendet anschließend aber die
   ersten N Zeitstempel statt der Zeitstempel derselben gültigen Zeilen
   (`ts = timestamp[np.arange(len(real))]`). Bei verworfenen Zeilen droht
   Fehlzuordnung. In unseren kleinen Proben kein solcher Fehler beobachtet.
   Die HF-Vorschau meldet allerdings CSV-Parsingprobleme außerhalb der Probe.
3. Tabelle IV zeigt beste Fensterlänge anhand Testaccuracy, keine unabhängige
   Validierung dieser Auswahl. Training nutzt feste Epochen; periodische
   Testauswertung beeinflusst im geprüften Code keine Checkpoint-Auswahl.
4. Klassen sind eher feine sitzende Alltagstätigkeiten als klassische
   Bewegungsklassen. Zahl und Vielfalt unabhängiger Versuchspersonen offen.
5. Vollständige Zeit-, Label-, Dateibestands- und Umgebungsprüfung fehlt.

Bewertung: interessante neue Datenquelle mit nachgewiesenen unregelmäßigen
Rohzeitfeldern und offiziellem RNN. Noch keine Zusage vollständiger
Paper-Reproduzierbarkeit oder Eignung als Hauptbenchmark.
