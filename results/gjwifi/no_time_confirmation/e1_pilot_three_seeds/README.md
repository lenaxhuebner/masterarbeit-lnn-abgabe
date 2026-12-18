# GJWiFi: CfC ohne Zeitterm, Bestätigung mit Seeds2/3

Sechs neue Trainings: Testpersonen3/4/10, Seeds2/3. Nur no_time, keine
zusätzliche Architektur-/Lernratensuche. Die drei no_time-Läufe von Seed1
und alle vollständigen CfC-/LSTM-Referenzen werden unverändert übernommen.

Feste Konfiguration: H128, Backbone32x2, Encoder90->64->32 mit GELU und
Dropout0.1, maskierte last/attention/max/attention-std-Aggregation.
AdamW, Lernrate0.0015, Weight Decay0, Batch64, höchstens100Epochen,
Early Stopping15 anhand Validierungsverlust. Kein zusätzlicher Trainingsverlust.
Entfernt wird allein time_a; Gate sigmoid(time_b(z)). Gesamtparameter29.991
gegenüber34.215 beim vollständigen CfC. Die übrigen Initialgewichte stimmen
je Trainings-Seed exakt mit dem gleich initialisierten vollständigen Modell
überein. Ein CPU-Vorabcheck bestätigt Formeln, Padding, Zeitunabhängigkeit
und Gradienten; jeder neue Trainingsworker prüft erneut seine Initialgewichte.

Nach jedem Training: vorhandener best-val-loss-Checkpoint, Test ohne
Zusatzverlust und mit50Prozent iid/blockweisem Verlust, Blocklänge8,
Masken1..5 wie zuvor, native Restabstände, keine Interpolation.
Maskenkennungen, Testgrößen und verbleibende Paketanteile werden gepaart
gegen die Referenzen geprüft. Kein Test zur Checkpoint-Auswahl.

plan.json enthält Jobs, Konfigurationen, Quellen-/Split-/Referenz-Prüfsummen.
source_snapshot sichert die verwendeten Quelldateien. Ergebnisse:
results_summary.json/csv. Erst Maskenmittel pro Person/Seed, danach gleiche
Gewichtung der drei Seeds und drei Personen; eigene verlustfreie Referenz
für f1_change_vs_clean_pp. Streuung der Personenmittel über Trainings-Seeds
wird als Stichprobenstandardabweichung berichtet, kein Signifikanznachweis.

Explorativer Pilot mit ausgewählten Personen und bereits bekannten Tests.
Die Entfernung verändert auch die Parameterzahl. Eine bestätigte Verbesserung
isoliert deshalb weder Kapazität noch Optimierung als Ursache.

Parallel zum bestehenden EHUNAM-LTC-Training; dieses wird nicht verändert.
Eigene Trainings/Auswertungen sequenziell, CUDA-Limit28Prozent. Neue Worker
starten erst ab3GiB freiem GPU-Speicher, Plattenreserve1GiB. Unter Last
können beide Versuche länger dauern. STOP_AFTER_CURRENT stoppt zwischen Jobs.

```bash
tail -f results/gjwifi/no_time_confirmation/e1_pilot_three_seeds/queue.log
```

queue_status.json nennt Worker, Phase und Epochenlog. Gemeinsame Workerfunktionen
akzeptieren jetzt zusätzlich den Trainings-Seed; alte Aufrufe verwenden
unverändert Seed1. Checkpoints der Ablation erfordern den passenden Zellmodus.
