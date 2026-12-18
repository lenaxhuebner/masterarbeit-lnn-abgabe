# GJWiFi: verkürzte CfC-Komponentenkontrollen

Neun Trainings: no_time, fixed_half und single, jeweils für Testperson 3, 4
und 10 mit Trainings-Seed 1. Dichte CfC-Zustandsdimension 128, Backbone
32 Neuronen und zwei Schichten. Encoder und maskierte Aggregation bleiben
wie im abgeschlossenen Kapazitätsvergleich. Kein zusätzlicher Trainingsverlust.

- no_time: time_a entfernt, Gate sigmoid(time_b(z)); 29.991 Parameter.
- fixed_half: beide Gate-Köpfe entfernt, Kandidatengewicht jeweils 0,5;
  25.767 Parameter.
- single: zusätzlich ff2 entfernt, neuer Zustand tanh(ff1(z));
  21.543 Parameter.
- Vollständiger CfC als vorhandene Referenz: 34.215 Parameter.

Die Zellen werden nur im jeweiligen Workerprozess ersetzt. Projektmodelle
und parallele Trainings anderer Projekte bleiben unverändert. Abgeleitete
Trainings-Summaries kennzeichnen den Zellmodus; ein Checkpoint darf nur
mit der zugehörigen Ablationszelle geladen werden.

Feste Lernrate 0,0015, AdamW, Weight Decay 0, Batchgröße 64, höchstens
100 Epochen, Early Stopping nach 15 Epochen ohne Verbesserung des
Validierungsverlusts. Keine Lernratensuche und keine Seed-Wiederholungen.
Die Testauswertung erfolgt erst nach der Checkpoint-Auswahl.

Auswertung pro Training ohne Zusatzverlust sowie mit 50 Prozent iid- und
blockweisem Verlust (Blocklänge 8). Fünf Verlustmasken mit Seeds 1 bis 5
pro positiver Verlustbedingung, echte verbleibende Zeitlücken, keine
Interpolation. Die Modelle erhalten identische Masken über den bestehenden
deterministischen Datenloader. Masken-IDs, Testgrößen und verbleibende
Paketanteile werden gegen die vorherige CfC-Auswertung geprüft.

Referenzen sind ausschließlich die vorhandenen Seed-1-Ergebnisse von
LSTM128, LSTM63 und CfC128 für dieselben drei Personen, nicht die
Drei-Seed-Mittelwerte. Referenzdateien und Checkpoints werden über SHA256
festgehalten. Gemeinsame Initialgewichte aller erhaltenen Modellteile
stimmen bei Seed 1 exakt mit dem vollständigen CfC überein.

Vorprüfungen: Zellformeln, exakte Zeitunabhängigkeit, Padding-Invarianz,
endliche Gradienten und Parameterzahlen. Siehe preflight.json. plan.json
enthält alle Konfigurationen, Quell- und Split-Prüfsummen; source_snapshot
sichert die verwendeten Quelldateien.

Ergebnisse in results_summary.json/csv: Maskenmittel je Person, danach
gleiches Gewicht der drei Personen. macro_f1_change_pp ist die Veränderung
gegenüber der jeweiligen verlustfreien Referenz desselben Modells.
Teilmittel werden nur bei allen drei Personen einer Variante ausgegeben.

Explorativer Pilot mit einem Seed und drei ausgewählten Personen. Entfernte
Köpfe reduzieren gleichzeitig die Parameterzahl; keine kapazitätsgleiche
Isolation. Eine feste Lernrate kann unterschiedlich gut zu den Varianten
passen. Folgerungen zu einem einzelnen ursächlichen Mechanismus bleiben
daher eingeschränkt. Auffällige Unterschiede können später mit weiteren
Seeds und gegebenenfalls Größenausgleich geprüft werden.

Sequenzielle GPU-Worker, mindestens 2 GiB frei vor Start, CUDA-Speicherlimit
28 Prozent und 1 GiB freier Plattenreserve. STOP_AFTER_CURRENT stoppt zwischen
Jobs. Der CUDA-Speichercheck dient als Fallback bei nicht verfügbarem NVML.

Fortschritt:

```bash
tail -f results/gjwifi/gate_controls/e1_pilot_seed1/queue.log
```

queue_status.json nennt den laufenden Job und dessen Epochenprotokoll.
Geschätzte Gesamtdauer: 3–5 Stunden, abhängig von Early Stopping und GPU-Last.
