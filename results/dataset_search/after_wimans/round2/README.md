# Weitere Suche nach HomeHAR – 19. Oktober 2026

**Historischer Stand vor der Modellfreigabe:** Eine veröffentlichte RNN-
Referenz ist inzwischen keine Voraussetzung mehr. Aktuelle Bewertung:
[modellunabhängiger Vergleich](../model_independent/README.md).

Anforderung unverändert: originale Paketdaten mit Zeitbezug, offizieller
RNN-Code und eindeutig zuordenbares reproduzierbares Paper-Experiment.
Keine Trainingsläufe gestartet. Keine vollständige neue RNN-Reproduktionskette
bestätigt. Gegenüber den ersten Treffern wurden Loader und Modellcode gelesen.

## WiFall (RS2002): gute Rohdatenbasis, RNN-Referenz fehlt

- Daten: https://huggingface.co/datasets/RS2002/WiFall
- Geprüfte Datenrevision: `c55c8c70d6c945e7ee81034ed6c7ee7c0b4199de`.
- Original-KNN-MMD: https://github.com/RS2002/KNN-MMD
  Commit `2f0e1e9e71d5fdc3396d74a68a7d928a8bf61173`.
- CSI-BERT2: https://github.com/RS2002/CSI-BERT2
  Commit `4336889f8311c4ffcde4e65fe8103f3f15d1af83`.

Das vollständige öffentliche ZIP (29.360.158 Byte) wurde geladen und alle
928 CSV-Dateien gelesen. **232.941 Paketzeilen, keine beim strikten Feld-/
CSI-Längentest verworfenen Zeilen**; jedes Paket enthält 104 Integerwerte,
also 52 komplexe CSI-Komponenten. Keine Aussage über jede denkbare Form
inhaltlicher Beschädigung. Zeitfelder `timestamp` und `local_timestamp`,
zusätzlich unabhängig fortlaufendes `seq` vorhanden. Keine nachgewiesene
gerätekalibrierte Zeitpräzision oder exakte TX-Paketverlustquote.

Es gibt zehn Personenverzeichnisse und fünf Klassenverzeichnisse:
fall 464, Jump 116, sit 116, stand 114, walk 118 Dateien.
**ID2 enthält 640 Dateien, jede andere ID nur 32.** Somit erhebliche
Personen-/Klassenunwucht. Die HF-Dataset-Card ist ausdrücklich automatisch
generiert; ihre Aussage zu 60-Sekunden-Beispielen passt nicht zu den gelesenen
CSV-Dateien, die ungefähr drei Sekunden umfassen.

Median der Gerätezeitabstände je Datei: **11.228,5–13.826,5 µs**, also
grob 72–89 Hz, nicht pauschal 100 Hz. Größter positiver Abstand vor
Überlaufkorrektur 140.756 µs. Einziger negativer Übergang:
`WiFall/ID2/fall/2023-11-13_22-26-16-974_104_1.csv`,
`4294964385 → 9635`. Mit `+2**32` beträgt der Abstand 12.546 µs;
`seq` geht dabei 355071 → 355072 und die Hostzeit läuft vorwärts.
Das ist ein nachvollziehbarer uint32-Überlauf, kein Beleg eines beschädigten
Zeitfelds wie bei HomeHAR. Die negative unkorrigierte Dateidauer in
`WiFall/raw_audit.json` stammt genau daher. Sonst keine negativen Übergänge.

**Hürde:** Das geprüfte KNN-MMD-Modell ist ein ResNet18-Encoder mit
Verteilungsanpassung. CSI-BERT und CSI-BERT2 veröffentlichen Transformer;
in den geprüften Dateien keine passende offizielle LSTM-/GRU-Reproduktion.
Der Original-Konverter paart außerdem `x[2*i]` mit `x[2*i-1]`, was gegenüber
einer benachbarten I/Q-Paarung auffällig ist; die Originalinterpretation muss
vor einer Reproduktion geklärt werden. Rohdaten wurden unabhängig davon mit
`json.loads` geprüft; fremde `eval`-/Pickle-Dateien wurden nicht ausgeführt.

Bewertung: **gute konkret geprüfte Alternative für einen eigenen
LSTM–CfC-Vergleich**, aber keine Erfüllung der geforderten veröffentlichten
RNN-Referenz. Dieses Kriterium wurde nicht stillschweigend aufgegeben.

## Nexmon-HAR + prunedAttentionGRU

- Datenpaper: https://www.mdpi.com/2076-3417/11/19/8860
- Datensatz-DOI: https://doi.org/10.21227/xr6j-0255
- GRU-Paper: https://www.mdpi.com/1424-8220/25/5/1547
- Code: https://github.com/harikang/prunedAttentionGRU
- Commit: `0255fc9298d634952b77b49d6d08432e08b74967`.

Original-Datenpaper beschreibt PCAP-Aufnahme und LSTM-Experimente. Die
genannte Dataport-Seite konnte in dieser Recherche nicht abgerufen werden;
kein Beweis, dass die Daten fehlen. Keine Roh-PCAP-Probe geladen.
Der spätere offizielle Attention-GRU erwartet für HAR-1 fertige
X_train/X_test-NPYs, für HAR-3 vorgeschnittene CSVs. Roh-PCAP → diese Arrays
und veröffentlichter Split bleiben unbestätigt. `HARsetting.txt` nennt
HAR Experiment-3, obwohl die README HAR-1 als Beispiel zeigt.
`main.py` reicht den Testloader an `train_model`; dort wird pro Epoche die
beste Testaccuracy für den Checkpoint verwendet. MixUp wird auch in der
Testphase zufällig gewählt. Damit keine derzeit belastbare Empfehlung
für eine direkte Paper-Reproduktion mit unabhängiger Testauswertung.

## Widar3 + RFBoost / RF-CRATE

- https://github.com/aiot-lab/RFBoost
  Commit `f7b71a7a42ef26f51dceb7c8bae6685d202aae17`.
- https://github.com/rfcrate/RF_CRATE
  Commit `a7fdcbeab45819bff941c184280f44efc0674d98`.

RFBoost bietet CNN-GRU und trainierbare Konfigurationen, aber erwartet
vorverarbeitete NPZ-pp-Daten. Vollständige Rohpaket-zu-NPZ-Kette unbestätigt.
RF-CRATE kann mit CSIKit tatsächlich ursprüngliche Widar-DATs laden; das ist
mehr als eine bloße Behauptung von Rohdatenunterstützung. Sein geprüfter
CNN-GRU-Vergleich `widar3G6_widar3.yaml` verwendet jedoch `dense_dfs_amp`,
also gespeicherte Spektrogramme. Die Roh-CSI-Alternative des Loaders gibt
keine Paketzeitstempel zurück. Damit native Paketzeiten im RNN weiterhin
kein direkt reproduzierter Originalversuch. Zudem Gestenerkennung.
OPERAnet-Konfigurationen dieses Repositories verwenden UWB, nicht WiFi;
kein WiFi-RNN-Nachweis durch diese Konfigurationen.

## Weitere überprüfte Spuren

- **DeepSeg:** Originalklassifikator `networkCNN.py` ist CNN, kein RNN.
  Zeitlich dokumentierte Rohdaten bleiben für eigenen Benchmark interessant.
  Commit `a0f0d115b427f328280c4df4ae7ed2b6be1bac35`.
- **Glasgow 2026 GRU-Baselines:**
  https://www.mdpi.com/1424-8220/26/12/3821 und
  https://github.com/research001A/DatasetsCodes.
  `code.txt` ist vorhanden, aber der gelesene Stand lädt UT-HAR mit festen
  train/val/test-Dateien; keine bestätigte Datenanbindung aller vier im
  Paper genannten Datensätze. WiPE-FaLl ist laut Originaldatenarchiv
  https://researchdata.gla.ac.uk/1623/ nur auf Anfrage verfügbar, umfasst
  einen Probanden und nutzt USRPs. Keine bestätigte Original-Paketzeitkette.
- **MoWA / ReWiS:**
  https://github.com/GachonMoWA/MoWA_Wi-Fi-Sensing, Commit
  `c331023bbe5de5068374d73db350dd8bb8173788`. Mehrere Modelle vorhanden,
  eigene Aufnahmesammlung laut README privat; eindeutiger zugehöriger
  Paper-/Ergebnisstand nicht bestätigt. Kein neuer vollständiger Audit.
- **UniFi / CommCSI-HAR:** erneute Prüfung der aktuellen Original-README
  https://github.com/nesl/FuseFi bestätigt offline MATLAB-Sanitization vor
  der veröffentlichten zeitbewussten Attention/GRU-Stufe. Kein öffentlich
  verifizierter neuer Rohdatenzugang in dieser Runde gefunden.

Ergebnis: **Kein neuer Kandidat erfüllt bereits alle drei Anforderungen.**
WiFall hat jetzt einen konkret geprüften Rohdatenbestand, verliert aber
gegen die Anforderung einer veröffentlichten RNN-Referenz. Weitere Namen
werden deshalb nicht als bereits geeignete Empfehlungen ausgegeben.
