# Absicherung der Paketwiederholung mit Trainings-Seeds 2 und 3

Vorhandene LSTM128-, LSTM63- und CfC128-Checkpoints, Testpersonen3/4/10.
Keine neuen Trainings und keine erneuten Reihenfolgetests. Lernratenfaktor1
aus dem vorherigen Kapazitätsvergleich. Seeds2/3 ergänzen die bereits
fertigen Seed1-Auswertungen.

Identische Kontrollen wie zuvor: identity, repeat_split und repeat_zero.
Ohne Verlust wird die Paketanzahl verdoppelt; nach 50Prozent iid- oder
blockweisem Verlust wird die Paketanzahl vor Verlust durch gleichmäßig
verteilte Kopien wiederhergestellt. Die Amplituden enthalten keine neuen
Messwerte. Die Gesamtdauer bleibt erhalten. repeat_split teilt Restabstände
auf Kopien auf, repeat_zero ergänzt zusätzliche Nullzeitupdates. Bei split
werden ankommende Werte teilweise schon vor ihrer echten Ankunft verwendet;
dies ist eine Diagnose, kein kausales Verfahren zur Wiederherstellung.

Masken1..5 bei positiver Verluststufe, Blocklänge8, erste/letzte Pakete
erhalten. Transformationscode wird aus der ersten Untersuchung wiederverwendet.
Jeder neue Worker prüft die unveränderte Auswertung gegen seine bisherige
Referenz. Transformations-Hashes, Sample-IDs und Labels werden zusätzlich
exakt gegen Seed1 geprüft. Alle drei Modelle erhalten dieselben Batches.

594 neue Modellmetriken; mit297 übernommenen Seed1-Metriken insgesamt891.
Ergebnisse: results_summary.json/csv, paired_person_seed_means.csv und
Vorhersagearchive unter seed_2/predictions und seed_3/predictions.
Gemittelt wird zuerst über Masken innerhalb Person/Seed, dann über Seeds
je Person und gleich über drei Personen. Die CSV berichtet zusätzlich
die Stichprobenstandardabweichung der drei Personenmittel je Trainings-Seed
und die Anzahl positiver gepaarter Änderungen unter den neun Person/Seed-
Kombinationen. Diese sind keine neun unabhängigen Testpopulationen.

plan.json enthält Quellen-, Split-, Referenz- und Checkpoint-Prüfsummen.
source_snapshot hält den Code fest. Bestehende Seed1-Ergebnisse und alle
Checkpointgewichte bleiben unverändert. Der gemeinsam verwendete Worker
akzeptiert nun zusätzlich einen Trainings-Seed für korrekte Metadaten;
sein Standard bleibt Seed1, seine Transformationsberechnung unverändert.

Explorativer Drei-Personen-Pilot. Wiederholungen verändern Rekurrenz UND
Aggregation; drei Trainings-Seeds isolieren diesen Unterschied nicht.
Es werden weder statistische Unabhängigkeit der Folds noch Signifikanz
allein aus der Richtung der Änderungen abgeleitet.

```bash
tail -f results/gjwifi/repetition_confirmation/e1_pilot_three_seeds/queue.log
```

queue_status.json nennt den aktuellen Personen-/Seed-Worker und sein
Protokoll. Sequenzielle Auswertung, CUDA-Limit28Prozent, mindestens2GiB
GPU-Speicher vor Start und1GiB Plattenreserve. STOP_AFTER_CURRENT stoppt
zwischen Workers. Erwartete Laufzeit wenige Minuten bei freier GPU.
