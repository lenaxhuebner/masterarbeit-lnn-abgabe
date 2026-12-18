# WISDOM: CfC-NCP und LTC

Beide Varianten werden auf denselben vorbereiteten
100 × 48-Fenstern wie LSTM und dichtes CfC geprüft. Die GPU-Läufe werden
nacheinander ausgeführt: zuerst CfC-NCP, anschließend automatisch LTC.

## Stand

CfC-NCP ist abgeschlossen: **71,50396 % Test-Accuracy**, **67,76322 %
Macro-F1**, 33 Epochen, ausgewertete Gewichte aus Epoche23. Dauer448,22s.
Vorhersagen, Konfusionsmatrix und identische Testfenster sind unabhängig
geprüft; erneutes Laden des Modells stimmt bis auf8,35e-7 mit den
gespeicherten Wahrscheinlichkeiten überein.

LTC wurde danach gestartet und läuft weiter. Aktueller Fortschritt steht in
seinem `status.json`. Die automatische Abschlussprüfung wartet auf das Ende
beider Läufe und erstellt anschließend den gemeinsamen
[Ergebnisbericht](RESULTS.md), `comparison.json` und `comparison.csv`.
[Status der Abschlussprüfung](finalization_status.json).

Die Abschlussprüfung berechnet die Metriken aus den bereits gespeicherten
Vorhersagen erneut, prüft das erneute Laden der Modellexporte und startet
weder zusätzliche Trainingsläufe noch Hyperparametersuche.

## Modelle

### CfC-NCP

- Entspricht der Verdrahtungsvariante aus `AutoNCPCfCClassifier` in
  `src/models/cfc.py`: `AutoNCP(70, 6, sparsity_level=0.2, seed=22222)`
  und `ncps.torch.WiredCfCCell`, mode=`default`.
- Interne Neuronengruppen: 39 Inter-, 25 Command-, 6 Motorneuronen.
- Die sechs Motor-Ausgänge sind direkt die Klassenlogits, ohne zusätzlichen
  Dense-Klassifikator; anschließend Softmax für die Keras-Lossfunktion.
- Derselbe BatchNorm-Eingang wie bei den bisherigen WISDOM-Läufen.
- 21.092 trainierbare Parameter; 26.367 insgesamt einschließlich fester
  Masken und BatchNorm-Statistiken. Nicht parameterbudgetgleich zum LSTM.

### LTC

- Zwei vollständig verbundene `ncps.torch.LTCCell`-Schichten mit Zuständen
  70 → 35; danach Dense6/Softmax und derselbe BatchNorm-Eingang.
- Wie `src/models/ltc.py`: sechs ODE-Unterschritte, implizite positive
  Parameter über Softplus und `elapsed_time.clamp_min(1e-6)`.
- Wie der Projektwrapper werden rohe Zellzustände an nächste Schicht und
  Klassifikator übergeben, nicht die affine Ausgabe von `LTCCell`.
- 48.813 als trainierbar deklarierte Parameter, davon 210 unbenutzte
  affine Zell-Ausgabeparameter wie im Projektwrapper. Tatsächlich mit der
  Loss verbunden: 48.603. Insgesamt 60.844 einschließlich fester Masken
  und BatchNorm-Statistiken. Zum Vergleich hat das LSTM 48.472 trainierbare
  Parameter bzw. 48.568 insgesamt.
- Die Keras-Meldung fehlender Gradienten für `output_w`/`output_b` ist in
  dieser quellgleichen Umsetzung erwartet: diese vier Tensoren gehören zur
  unbenutzten affinen Zell-Ausgabe und beeinflussen weder Zustand noch Loss.

## Gemeinsames Versuchsprotokoll

- Keine Neuaufteilung oder Neuvorverarbeitung: exakt derselbe vorbereitete
  Bestand und dieselben 758 Testfenster wie bei LSTM und dichtem CfC.
- 6.138 Training, 682 Validierung, 758 Test; Array-SHA256 wird geprüft.
- Paketabstände aus den vorhandenen Mikrosekunden erst in float64
  differenziert und in Sekunden umgerechnet, danach float32.
- Erster Eingabeabstand0; nur LTC begrenzt ihn intern auf1µs.
- Seed1, Batch8, Adam lr0.001 und übrige Keras-Defaults, maximal100 Epochen.
- Val-Loss-EarlyStopping wie zuvor: min_delta0.0001, Patience10,
  start_from_epoch5, beste Gewichte bei Early Stopping wiederherstellen.
- Zeitlich letzter Zustand bzw. letzte Motor-Ausgänge, kein zusätzlicher
  MLP-Encoder oder Attention-Auswertung.
- Identische TF2.15.1/Keras2.15.0-Umgebung, echte GPU-Läufe mit XLA.
- Test erst nach dem jeweiligen Lauf; keine Hyperparameterwahl anhand Test.

## Adapter- und Trainingsprüfung

Zur Beibehaltung von Keras-BatchNorm/Optimierer/EarlyStopping wurden die
Projekt-Zellgleichungen wie beim dichten CfC in TensorFlow abgebildet.
Initialwerte stammen aus echten ncps.torch-Zellen mit Seed1.

Für beide Varianten wurden Einzelzell-Ausgaben, Zustände, Gradienten nach
Input/Zustand/Δt und eine vollständige Sequenz gegen diese echten PyTorch-
Zellen geprüft. Ausgaben/Zustände stimmen bis unter5e-7 überein. Die
Zeitgradienten des LTC sind nahe kleinen Δt groß; hier gilt die dokumentierte
Kombination aus relativer Toleranz5e-4 und absoluter Toleranz2e-5.
Alle Paritätsprüfungen sind bestanden.

Je ein GPU-Trainingsbatch mit echten Trainingsdaten ist endlich und
fehlerfrei. Die dafür verwendeten Modelle wurden verworfen; die vollständigen
Läufe starten von den untrainierten Referenzgewichten.

- [Referenzen und Parameterzählung](../liquid_setup/references.json)
- [CfC-NCP-Parität](../liquid_setup/ncp_parity.json)
- [LTC-Parität](../liquid_setup/ltc_parity.json)
- [CfC-NCP-GPU-Prüfung](../liquid_setup/ncp_gpu_smoke.json)
- [LTC-GPU-Prüfung](../liquid_setup/ltc_gpu_smoke.json)

## Verlauf und Artefakte

[Queue-Status](status.json),
[CfC-NCP-Lauf](../runs/cfc_ncp_70_paper100x48_seconds_seed1),
[LTC-Lauf](../runs/ltc_70_35_paper100x48_seconds_seed1).

Je Lauf werden Konfiguration, Befehl, Code-Snapshots, Paketversionen,
`history.csv`, `status.json`, nach Abschluss `metrics.json`, Testvorhersagen
und das gespeicherte Modell gesichert. Es ist zunächst je ein direkter
Seed1-Vergleich, keine eigene Hyperparameteroptimierung und kein LOSO-Test.

Implementierung: `scripts/wisdom_liquid_tf.py`,
`scripts/prepare_wisdom_liquid_references.py` und
`scripts/run_wisdom_liquid_queue.py`; gemeinsamer Trainer mit
`--temporal cfc_ncp` bzw. `--temporal ltc`.
