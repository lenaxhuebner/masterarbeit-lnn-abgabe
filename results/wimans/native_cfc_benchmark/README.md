# Kurzer CfC-Laufzeitbenchmark auf nativen WiMANS-Paketen

Messung auf der RTX 3070 Ti in der isolierten PyTorch-2.0.1-Umgebung.
Modell: `src/models/wimans_native_cfc.py`, BatchNorm gültiger Pakete,
CfCCell(270,512), Backbone 128/default/lecun_tanh, letzter Zustand,
Linear(512,54). Kein Pooling. Originale Paketintervalle werden in
Millisekunden übergeben; der erste Abstand ist null. Batchgröße 16.

Zwei reproduzierbar ausgewählte Trainingsbatches und ein Testbatch aus dem
bestehenden Split, jeweils ungefähr 2.800–3.000 Pakete pro Aufnahme.
Gemessen werden Vorwärtsrechnung, BCE, Rückwärtsrechnung und Adam-Schritt.
Die Zielvektoren sind synthetisch: Dieser Benchmark misst ausschließlich
Rechenzeit und Speicher, keine Erkennungsleistung. Drei Trainingsmessungen
und drei Inferenzmessungen nach separatem Warm-up. torch.compile wird nur
auf die gemeinsame CfC-Zelle angewendet.

Ergebnis der Stichprobe:

- Training: rund 3,0 Sekunden pro Batch.
- Inferenz: rund 0,45 Sekunden pro Batch.
- Geschätzte vollständige Epoche (94 Training-/24 Testbatches): 295 Sekunden.
- 200 Epochen: etwa 16,4 Stunden.
- Zehn Seeds mit je 200 Epochen: etwa 164 Stunden / 6,8 Tage.
- Spitzenspeicher der aktiven PyTorch-Tensoren: etwa 0,76 GiB.

Es handelt sich um eine Hochrechnung aus wenigen Batches, keine gemessene
vollständige Epoche. Berichte/Checkpoints und zukünftige Auslastungsänderungen
sind nicht enthalten. Die einmalige Trainingskompilierung/Warm-up betrug
etwa 33 Sekunden und ist von der Hochrechnung ausgeschlossen.

Das laufende LSTM wurde vorübergehend per SIGSTOP pausiert und anschließend
per SIGCONT fortgesetzt. Es behielt Gewichte, Optimizer und Zufallszustand.
`interruption.json` dokumentiert die Unterbrechung; eine LSTM-Epochenzeit
enthält diese Pause und muss bei Laufzeitprognosen ausgeschlossen werden.
Der CfC-Vollversuch wurde nicht gestartet.

Details: `result.json`, `benchmark.log`. Zur Wiederholung des
Laufzeitbenchmarks dient `scripts/benchmark_wimans_native_cfc.py`.
