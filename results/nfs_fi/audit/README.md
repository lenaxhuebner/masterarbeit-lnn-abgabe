# NFS-Fi: Rohdaten, Zeitachse und Reproduzierbarkeit

Prüfung vom 16. Oktober 2026. Geprüfter offizieller Code-Commit:
`17b0b8dd4109e13efe2efd9fc2f35c3f0c01881c`.

Ergebnis: Der Rohdatenexport ist für einen eigenen GRU–CfC-Vergleich mit
nativen Zeitabständen geeignet. Das öffentliche Demo ist jedoch keine
vollständige Implementierung des WiAnchor-Hauptversuchs. Die veröffentlichte
Accuracy lässt sich damit nicht als direkt reproduzierbares Ziel zusichern.

## 1. Frische Rohdatenprüfung

Quelle: [offiziell verlinkter Hugging-Face-Datensatz](https://huggingface.co/datasets/MadFrogL/NFS-Fi_A_Wi-Fi_Near-Field_Sensing_Dataset_for_Multi-Person_Activity_Recognition).
Aus `Raw_Data36-55.zip` wurde ausschließlich `Data_Domain48.mat` per HTTP-Range
heruntergeladen, dekomprimiert und gegen die ZIP-CRC32 geprüft. Datei:
57.114.401 Bytes; SHA256:
`859f2ce34f1356451cc1f9b39995330e6c71be87467bbfb5bd06da812f1912c3`.
Temporärer Ablageort: `/tmp/nfsfi_official_audit/Data_Domain48.mat`.

Die vollständige Domain enthält 624 Samples, alle mit Gültigkeitsflag 1.
Jedes Sample enthält komplexe CSI-Werte `(N,234)`, RSSI `(N,3)` und `time (N)`.
Die 234 CSI-Werte entsprechen zwei Empfangsströmen mit je 117 Subcarriern.
Alle geprüften Paket-/Zeitlängen stimmen überein; `num_point` stimmt mit N
überein. `time[-1]-time[0]` entspricht exakt dem gespeicherten `spanning`.

| Kennzahl, ausschließlich Domain48 | Ergebnis |
|---|---:|
| Paketanzahl gesamt | 29.031 |
| Paketanzahl pro Sample, Minimum / Median / Maximum | 30 / 45 / 88 |
| Zeitintervalle gesamt | 28.407 |
| Median der Intervalle | 21,036 ms |
| P99 der Intervalle | 349,893 ms |
| Größtes Intervall | 499,996 ms |
| Intervalle über 100 ms | 2.294 (8,075 %) |
| Median des sequenzweisen CV | 1,387 |
| Nichtpositive Intervalle | 0 |

Die Daten besitzen eine variable Paketanzahl und eine tatsächlich ungleiche
Zeitachse. Sie sind in dieser Domain nicht als feste regelmäßige Sequenz
exportiert. Kein Schluss auf sämtliche 56 Domains aus dieser Stichprobe.

Das Paper beschreibt das Auslesen von Zeitstempel, CSI und RSSI aus QoS-Data-
Paketen mit PicoScenes. Der zugängliche Rohbestand besteht bereits aus
segmentierten und mit Qualitätsmetadaten versehenen MAT-Samples; er ist kein
unveränderter kontinuierlicher PicoScenes-Mitschnitt. Der veröffentlichte
Verarbeitungscode beginnt mit diesen Samples. Eine vollständige unabhängige
Rückverfolgung zum ursprünglichen Capture ist damit nicht möglich.

Quellen: [Paper IV-A](https://arxiv.org/html/2510.17816v2#S4.SS1),
[Repository](https://github.com/DeepWiSe888/NFS-Fi).

## 2. Was die offizielle Verarbeitung mit der Zeit macht

Referenzen beziehen sich auf den oben festgehaltenen Commit, unter `Process/`:

- `function/func_form_data_label_pair.m`: übernimmt `raw_data_item.time`
  unverändert. Verwirft Samples mit Gültigkeitsflag 0. Bildet das Produkt eines
  CSI-Stroms mit dem konjugierten anderen Strom, keinen mathematischen Quotienten.
- `function/func_form_train_test_dataset.m`, Zeilen 31–34: erzeugt aus
  `[0; diff(time)] * 10` ein Sinus-/Kosinus-Embedding mit 16 Merkmalen.
  Zusammen mit RSSI und CSI-Merkmalen entstehen 370 Werte pro Paket.
- Zeilen 36–47: füllt kurze Sequenzen mit -1 auf 240 Positionen auf. Bei mehr
  als 240 Punkten wählt es bestehende Zeilen über `round(linspace(...))` aus.
  Keine zeitliche Interpolation im untersuchten Code. Das Zeit-Embedding wird
  allerdings VOR dieser Auswahl berechnet und anschließend nicht aktualisiert;
  bei langen Sequenzen passen die kodierten Differenzen dadurch nicht zu den
  Abständen zwischen den tatsächlich behaltenen Paketen.
- `func_proc_user_dataset.m` sammelt Min-/Max-Werte über die gesamte Domain,
  bevor Training, Anpassung und Test getrennt werden. Damit fließen spätere
  Testdaten in die Normalisierung ein. Für eine unabhängige Evaluation muss
  die Normalisierung auf die erlaubten Trainingsdaten beschränkt werden.

[Verarbeitungscode](https://github.com/DeepWiSe888/NFS-Fi/tree/17b0b8dd4109e13efe2efd9fc2f35c3f0c01881c/Process)

## 3. Demo und Paper sind verschiedene Experimente

Abgleich mit arXiv v2 und der im selben Repository abgelegten
`Files/manuscript.pdf`; beide beschreiben denselben relevanten Versuchsaufbau.

| Aspekt | Paper-Hauptversuch | Öffentliches Demo, Standardwerte |
|---|---|---|
| Zielpersonen | 56 nacheinander | Nur Domain 1 |
| Quellpersonen | 6 zufällig außerhalb der Zielumgebungen | 4 zyklische Nachbarn |
| Beschriftete Zielbeispiele | 10 je verfügbarer Klasse | 30 je Klasse |
| Fehlende Anpassungsklassen | HS und RT | Keine, Flag standardmäßig false |
| Verlust / Inferenz | Margin, Ankerabgleich, kombinierte Entscheidung | CE, Quell-Replay, normale Klassifikation |

Das Demo implementiert GRU-Vortraining und Fine-Tuning, aber keinen erkennbaren
WiAnchor-Ankerverlust oder die kombinierte Ankerinferenz. Es friert außerdem
andere Module ein und verwendet andere FT-Lernraten. Besonders problematisch:
`main_demo.py`, Zeilen 230–242, stoppt anhand der Ziel-Test-Accuracy über 90 %.
Dieser Test beeinflusst somit die Trainingsdauer. Ein gesonderter
Validierungssatz ist für einen eigenen belastbaren Versuch notwendig.

Quellen: [Paper V-A und V-C](https://arxiv.org/html/2510.17816v2#S5),
[Demo](https://github.com/DeepWiSe888/NFS-Fi/blob/17b0b8dd4109e13efe2efd9fc2f35c3f0c01881c/main_demo.py).
Die berichteten rund 90,4 % gelten nach Zielpersonen-Anpassung mit WiAnchor,
nicht für einen unveränderten GRU-Source-only-Vergleich.

## 4. Modell und vorhandenes Projekt

Das offizielle Modell ist `MLP → GRU(64, eine Schicht) → Projektion → Linear`.
Es gibt den Zustand am letzten gültigen Index an die Projektion weiter.
Ein CPU-Forward-Pass mit synthetischen Eingaben funktionierte: vier Ausgaben
mit zehn Klassen, endlich, 84.170 Parameter. PyTorch meldet Warnungen zu
InstanceNorm-Dimensionen und wirkungslosem GRU-Dropout bei einer Schicht;
dieser Lauf belegt nur die technische Ausführbarkeit. Keine Accuracy-Reproduktion.
Ergebnis: `official_gru_smoke.json`.

Die lokalen Rohdateien waren zu Beginn dieser Prüfung nicht vorhanden. Im
Projekt existiert bereits ein Cache mit 64.770 Samples aus 56 Domains. Die
Differenz zu den publizierten 64.823 ist hier nicht vollständig aufgeklärt.
Das lokale Manifest protokolliert sechs zeitlich umsortierte Samples und 40
Domain-Korrekturen; das sind Angaben des bestehenden Caches, kein neuer
Vollaudit aller ursprünglichen Domains. 155 gecachte Sequenzen sind länger
als 240 Punkte.

Für alle 624 Domain48-Samples wurden die lokalen Cachezeiten mit der frisch
geladenen Rohdatei verglichen. Die größte Abweichung beträgt 5,97e-8 s,
entsprechend der lokalen float32-Speicherung relativer Zeiten. Keine Punkte
wurden in dieser Domain vom bestehenden Cache entfernt. Details:
`domain48_raw_probe.json`.

Die vorhandene lokale Pipeline ist ein eigenes Versuchsdesign: logarithmierte
Amplitude, andere Phasenskalierung, normalisierte Trainingsmerkmale, separate
Zeitabstände und Gruppen-Holdouts. Die lokalen MLP-LSTM-/CfC-Konfigurationen
verwenden außerdem andere Modellgrößen und Aggregation. Sie sind daher keine
Reproduktion des offiziellen GRU-Demos oder des WiAnchor-Papers.

## 5. Konsequenz für die Auswahl

NFS-Fi erfüllt den praktischen Bedarf nach paketbezogenen komplexen Messwerten
und unregelmäßigen Zeitfeldern deutlich besser als der geprüfte NTU-Fi-Export.
Es erfüllt bisher NICHT das Ziel „Paper-Code unverändert starten und die
veröffentlichte Hauptzahl reproduzieren“.

Für einen eigenen Vergleich: Rohdaten verwenden, Punkte und Zeitabstände
erhalten, Split und Normalisierung vor dem Training fixieren. Ein gemeinsamer
Encoder und Klassifikationskopf mit GRU bzw. CfC isolieren den zeitlichen
Modellwechsel. GRU mit Zeit-Embedding und CfC ohne/mit demselben Embedding
berücksichtigen, damit Architektur- und Informationsunterschiede erkennbar
bleiben. Source-only und Zielpersonen-Anpassung als getrennte Aufgaben behandeln.

Für eine Paper-Reproduktion fehlen vor allem die vollständige WiAnchor-
Implementierung und präzise Split-/Validierungsdefinitionen. Keine Autoren
wurden kontaktiert; es wurden keine Trainingsjobs gestartet oder bestehende
Experimente geändert.

Die Domainprüfung lässt sich mit `audit_raw_domain.py RAW.mat OUTPUT.json`
und der Projekt-Python-Umgebung wiederholen; Ausgabe dieser Wiederholung:
`domain48_recheck.json`.
