# WISDOM: LSTM durch unsere CfC-Zellen ersetzen

Ein CfC-Vergleich wurde auf dem bereits festgelegten
100 × 48-Bestand abgeschlossen. Der bestehende LSTM-Lauf bleibt erhalten.

## Ergebnis des ersten direkten Austauschs (Seed1)

| Kennzahl | LSTM 70 → 35 | CfC 70 → 35, echte Δt in Sekunden |
|---|---:|---:|
| Test-Accuracy | 95,1187 % | **71,1082 %** |
| Test-Macro-F1 | 95,2392 % | **69,9709 %** |
| Test-Loss | 0,15311 | 0,81719 |
| Testfenster | 758 | 758, identische Fenster und Reihenfolge |
| Epochen bis Abbruch | 79 | 17 |
| Wiederhergestellte Epoche | 69 | 7 |
| Trainingszeit einschließlich Endauswertung | 248,17 s | 233,95 s |

Der direkte CfC-Austausch liegt in diesem Lauf **24,0106 Prozentpunkte**
unter der LSTM-Accuracy. Die Konfiguration wurde nach Einsicht in das
Testergebnis nicht verändert und nicht nachoptimiert. Es handelt sich um
den ersten unverändert übernommenen Trainingsversuch mit gleich großen
Zuständen, nicht um eine validierungsbasierte CfC-Hyperparametersuche.
Dies belegt weder einen CfC-Vorteil noch eine generelle Unterlegenheit der
Architektur. Insbesondere unterscheiden sich zusätzlich Parameterzahl,
Initialisierung und verfügbare Zeitinformation.

Testvorhersagen wurden unabhängig erneut in Accuracy, Macro-F1 und
Konfusionsmatrix umgerechnet. Das Datenmanifest hat denselben SHA256 wie
beim LSTM; die Testlabels und ihre Reihenfolge stimmen exakt überein.
Die gespeicherten Gewichte entsprechen dem EarlyStopping-Bestzustand.

- [Vergleich als JSON](lstm_cfc_comparison.json)
- [CfC-Kennzahlen](runs/cfc_70_35_paper100x48_seconds_seed1/metrics.json)
- [CfC-Prüfprotokoll](runs/cfc_70_35_paper100x48_seconds_seed1/verification.json)
- [CfC-Klassenmetriken](runs/cfc_70_35_paper100x48_seconds_seed1/test_per_class_metrics.csv)

Die anschließende [Diagnose auf Trainings- und Validierungsdaten](cfc_diagnostics/README.md)
zeigt bereits schlechte Anpassung auf dem Training (74,42 % gegenüber98,45 %
beim LSTM) und stark auf das Fensterende konzentrierte lokale Eingabegradienten.
Die konkrete Optimierungs-/Architekturursache ist damit noch nicht isoliert.

## Architektur

| Bestandteil | LSTM-Referenz | CfC-Versuch |
|---|---|---|
| Eingaben | 100 × 48 Amplituden | identische Amplituden plus Paketabstände |
| Eingangsnormalisierung | Keras BatchNorm | dieselbe Keras BatchNorm |
| Zeitliche Schichten | LSTM 70 → 35 | CfC 70 → 35 |
| Sequenzauswertung | letzter Zustand | letzter Zustand |
| Klassifikator | Dense6, Softmax | Dense6, Softmax |
| Parameter insgesamt | 48.568 | 42.108 |
| Zeitinformation | keine | echte Δt in Sekunden, erster Schritt0 |

Verwendet werden die Zellgleichungen von `ncps.torch.CfCCell`, die auch
`src/models/cfc.py` verwendet: mode=`default`, Backbone mit einer Schicht
und64 Einheiten, LeCun-Tanh, Backbone-Dropout0, keine Mixed-Memory-Erweiterung.
Diese Backbone-Einstellungen entsprechen unserer EHUNAM-CfC-Konfiguration.
Es wird kein zusätzlicher MLP-Encoder oder Attention-Aggregator eingeführt;
der Versuch ersetzt gezielt die zeitlichen Schichten der WISDOM-Referenz.

Die Zustandsgrößen sind gleich, die Parameterzahlen nicht. Ein Ergebnisunterschied
trennt außerdem noch nicht den Architektureffekt vom Nutzen der zusätzlichen
Zeitinformation. Dafür wären weitere Zeit-Ablationen erforderlich.

## Daten und Training

Alle vorbereiteten Arrays und Provenienzdateien werden unverändert wiederverwendet,
einschließlich ihrer SHA256-Prüfung. Keine erneute Fenstererzeugung oder Aufteilung.
Damit sind Training/Validierung/Test und sämtliche Testfenster exakt dieselben
wie beim LSTM mit100 × 48. Originales Clipping und Fenstersplit bleiben erhalten.

- 6.138 Trainings-, 682 Validierungs- und758 Testfenster.
- Zeitabstände erst aus den gespeicherten float64-Mikrosekunden differenzieren,
  dann durch1e6 in Sekunden umrechnen und erst zuletzt nach float32 wandeln.
- Erster Abstand je Fenster0; alle übrigen Abstände müssen positiv und endlich
  sein. Beide CfC-Schichten erhalten dieselben gemessenen Paketabstände.
- Batch8, Adam lr0.001 und unveränderte Keras-Defaults, maximal100 Epochen.
- Dieselben Keras-EarlyStopping-Regeln: Val-Loss, min_delta0.0001, Patience10,
  start_from_epoch5, Wiederherstellung der besten Gewichte bei Early Stopping.
- Seed1. Die initialen CfC-/Klassifikatorgewichte wurden mit tatsächlichen
  PyTorch-Zellen und `torch.manual_seed(1)` erzeugt und verlustfrei übertragen.
- TensorFlow2.15.1/Keras2.15.0 und dieselbe RTX3070Ti wie die LSTM-Läufe.
  Für die benutzerdefinierte Rekurrenz ist XLA-Kompilierung eingeschaltet.
- Testauswertung nach Abschluss, keine Test-basierte Auswahl oder Nachoptimierung.

## Geprüfter TensorFlow-Adapter

Um die Keras-Normalisierung, den Optimierer und die Trainings-/EarlyStopping-
Semantik unverändert zu halten, laufen die CfC-Zellen über einen TensorFlow-
Adapter der PyTorch-Gleichungen. Der unveränderte `ncps.tf.CfCCell` ist kein
direkter Ersatz: In der vorhandenen Version unterscheiden sich die
Kandidatenaktivierungen und das Vorzeichen des Zeit-Gates.

Der Adapter wurde gegen **echte `ncps.torch.CfCCell`-Instanzen** mit identischen
Gewichten geprüft: Einzelzell-Ausgaben, Gradienten nach Eingabe/Zustand/Δt
für beide Schichten und eine vollständige gestapelte Sequenz. Maximale
absolute Abweichung über alle Prüfungen: unter6e-7. Ein separater GPU-
Trainingsbatch mit realen Trainingsdaten ist endlich und fehlerfrei;
dieses Testmodell wurde verworfen, der Lauf startet von den gespeicherten
untrainierten Gewichten.

- [Adapter](../../scripts/wisdom_cfc_tf.py)
- [Referenz und Initialisierung](cfc_setup/reference.json)
- [Paritätsprüfung](cfc_setup/parity.json)
- [GPU-Prüfung](cfc_setup/gpu_smoke.json)
- Gemeinsamer Trainer: `scripts/run_wisdom_original.py --temporal cfc`.

## Lauf und Ergebnisdateien

[CfC-Lauf](runs/cfc_70_35_paper100x48_seconds_seed1),
[LSTM-Referenz](runs/har_rnn_70_35_paper100x48_seed1).

`status.json` und `history.csv` zeigen den Verlauf. Nach Abschluss enthält
`metrics.json` die unabhängige Testauswertung und `cfc_70_35/` das Modell.
Befehl, Konfiguration, Zell-/Trainer-Snapshots und Paketversionen sind gespeichert.
Es handelt sich zunächst um je einen Seed; kein striktes LOSO-Protokoll.
