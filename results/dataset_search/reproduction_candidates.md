# Suche nach einem vollständig nachvollziehbaren Wi-Fi-RNN-Referenzexperiment

**Historischer Suchstand vom 16. Oktober.** WiMANS wurde inzwischen
reproduziert und für die weitere Projektauswahl abgeschlossen. Die aktuelle
[Nachfolgesuche vom 19. Oktober](after_wimans/README.md) bewertet insbesondere
CSI-Bench und dokumentiert die noch offene Rohzeitprüfung.

Stand: 16. Oktober 2026. Gesucht werden ursprüngliche Paketmessungen mit
Zeitbezug, offizieller RNN-Code und ein dokumentiertes Paper-Experiment.
Keine Trainingsreproduktion wurde ausgeführt. „Kandidat“ bedeutet hier
geprüfte Verfügbarkeit und Codeanalyse, nicht bereits erreichte Paper-Accuracy.

## Priorität: WiMANS mit dem offiziellen LSTM-Benchmark

- [Repository](https://github.com/huangshk/WiMANS), geprüfter Commit
  `c36f94f20a5834fed22c6c208bb893ae4ae3f4e4`.
- [Daten](https://www.kaggle.com/datasets/shuokanghuang/wimans).
- [Paper](https://arxiv.org/html/2402.09430v2), Abschnitt 4 und Tabelle 2.
- Kein neuer Datensatz gegenüber der früheren Übersicht, aber jetzt direkt
  auf die Verbindung von Rohpaketen und vollständigem LSTM-Experiment geprüft.

### Direkt geprüfte Datenherkunft

Die öffentlichen Kaggle-Endpunkte liefern einzelne Roh-MAT-Dateien und die
zugehörigen Amplituden-NPY-Dateien ohne Download des kompletten Datensatzes.
Die erste Probe `act_1_1` enthält 2.835 Paketstrukturen in `trace`, darunter
`timestamp_low`, `bfee_count`, Antennen-/Empfangsmetadaten und komplexe CSI mit
Form `(3,3,30)`. Die Annotation beschreibt eine ruhende Person im Klassenraum
bei 2,4 GHz. Die Paketzeitwerte sind streng aufsteigend, der Paket-Zähler
erhöht sich jeweils um eins. Das allein ist kein Nachweis verlustfreier
Übertragung, weil der Zähler kein unabhängig geprüfter TX-Paketzähler ist.

Der zugehörige veröffentlichte Amplitudenexport hat `(2835,3,3,30)` und
entspricht exakt `abs(csi).astype(float32)` für jedes Paket in gleicher
Reihenfolge. Damit ist für diese Probe keine zeitliche Interpolation zwischen
Roh-MAT und NPY vorhanden. Details und SHA256: `wimans_raw_probe.json`.
Weitere gegebenenfalls geprüfte Proben: `wimans_additional_probes.json`.
Eine Stichprobe belegt nicht automatisch die gesamte Aufnahmesammlung.

Der offizielle `benchmark/wifi_csi/preprocess.py` entspricht dieser Operation:
ein Amplitudenframe je Eintrag in `trace`, keine Rastererzeugung oder
Interpolation. Die Zeitinformation liegt im Roh-MAT; der Amplitudenexport
enthält diesen Zeitvektor nicht zusätzlich.

### Öffentlich vorhandene Reproduktionskette

| Bestandteil | Geprüfte Datei / Verhalten |
|---|---|
| Rohdaten → Amplitude | `benchmark/wifi_csi/preprocess.py` |
| Auswahl von Band, Umgebung, Nutzeranzahl | `preset.py` und `load_data.py` |
| Eingabelänge | Vorne mit Nullen auf 3.000 Pakete auffüllen, kein Interpolieren |
| Train/Test | `run.py`: 80/20, `random_state=39` |
| Modell | `model/lstm.py`: BatchNorm, AvgPool über zehn Punkte, LSTM(512), Linear |
| Optimierung | Adam, 1e-3, 200 Epochen, Batch 128 |
| Wiederholungen | zehn, Torch-Seeds 39–48 |
| Auswertung | Multi-Label-Klassifikation, Sigmoid-Schwelle 0,5, `result.json` |

Originaler Einstieg, nach Einrichtung der offiziellen Umgebung und Datenpfade:

```bash
python benchmark/wifi_csi/run.py --model=LSTM --task=activity --repeat=10
```

Die Standardauswahl ist Classroom, 2,4 GHz, alle Nutzeranzahlen 0–5. Der
zugehörige LSTM-Referenzwert in Tabelle 2 ist 59,2 ± 0,42 % für Activity.
Es handelt sich um nutzerbezogene Multi-Label-Auswertung, nicht um die
gewöhnliche Accuracy einer einzelnen Aktivitätsklasse pro Aufnahme. Ein
auf eine Person beschränkter Versuch wäre eine Erweiterung des Hauptbenchmarks.

### Einschränkungen vor einer endgültigen Auswahl

1. `train.py` wählt Gewichte anhand der besten **Test-Accuracy** über die
   Epochen; `lstm.py` wertet diese Gewichte erneut auf demselben Testset aus.
   Für eine Originalreproduktion müsste dieses Vorgehen erhalten und klar
   offengelegt werden. Eine unabhängige Validierung wäre eine gesonderte,
   methodisch veränderte Vergleichsreihe.
2. Das Modell mittelt je zehn aufeinanderfolgende Eingabepunkte. Die spätere
   Ausfallstudie braucht eine explizite Entscheidung, ob Ausfälle vor dem
   Pooling simuliert oder native Paketfolgen untersucht werden. Originales
   Padding/Pooling darf nicht stillschweigend als native Zeitachse gelten.
3. Vollständige Gleichheit der Paper-Zahl ist erst nach echten Läufen
   überprüfbar. Umgebung, Quellversion, Split und Metrik sind dafür festzuhalten.

## Andere geprüfte Kandidaten

| Referenz | Ergebnis der Quellen-/Codeprüfung |
|---|---|
| [ESP-Fi-HAR](https://github.com/AutoSmartGroup/ESP-Fi-HAR) | LSTM/GRU und Trainer vorhanden; Loader erwartet fertige `CSIamp`-Arrays mit 950 × 52 Werten. Keine hier verifizierte Rohpaket-/Zeitkette. Noch kein bestätigter Ersatz für NTU-Fi. |
| [RFBoost + Widar3](https://github.com/aiot-lab/RFBoost) | CNN-GRU, Umgebung, Runner und Splits vorhanden. README startet mit vorverarbeitetem NPZ-Paket; unterstützt derzeit DFS-Eingaben. Ende-zu-Ende-Abgleich von Rohpaketen zum angebotenen NPZ nicht bestätigt. |
| [DATTA + Widar3](https://github.com/StrohmayerJ/DATTA) | Konkrete Roharchive, Erzeugungscode, Training, Test und TTA vorhanden. Öffentliches Modell ist WiFlexFormer; kein einfacher RNN-Austausch im geprüften Modellbestand. |
| [FuseFi / vormals UniFi](https://github.com/nesl/FuseFi) | Zeitbewusster Attention-GRU-Code vorhanden. README beschreibt externe MATLAB-Sanitization vor dem bereitgestellten Python-Teil. Diese MATLAB-Kette und ein direkt nutzbarer Rohdaten-Download sind im geprüften Repository nicht enthalten. Keine bestätigte vollständige Reproduktionskette. |
| [UT-HAR Original](https://github.com/ermongroup/Wifi_Activity_Recognition) | LSTM-Code und Paketkonverter vorhanden; `interp_filename_change_for_input_3.m` erzeugt ein 1-ms-Raster mit `interp1(...,'previous')`. Die ursprünglichen Aufnahmen müssen gesondert verfügbar sein; der übliche `input_`-Export erfüllt die Rohzeit-Anforderung nicht. |
| NFS-Fi / NTU-Fi | Ergebnisse der bereits durchgeführten Detailprüfungen gelten weiter. NFS-Fi-Demo enthält nicht die vollständige WiAnchor-Methode; NTU-Fi-Export hat ungeklärte Zeitprovenienz. |

Geprüfte Zusatz-Commits: ESP-Fi-HAR `c8bf6aa0d680fa02695c85a82b05e79b3ebb10c4`,
RFBoost `f7b71a7a42ef26f51dceb7c8bae6685d202aae17`,
DATTA `2c65f917437cc847521ad0816ce17b43a208a7e2`.

Fazit der Suche: WiMANS ist der derzeit am besten belegte neue Kandidat für
einen vollständigen Original-LSTM-Lauf mit zugänglichen Rohpaketen. Seine
Multi-User-Aufgabe und Test-basierte Modellauswahl sind wesentliche Grenzen.
Kein Kandidat wird hier als bereits erfolgreich reproduziert ausgewiesen.
