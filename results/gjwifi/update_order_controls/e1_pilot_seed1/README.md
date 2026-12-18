# GJWiFi: Anzahl der Zustandsupdates und lokale Reihenfolge

Reine Auswertung eingefrorener Checkpoints, kein neues Training. LSTM128,
LSTM63 und vollständiger CfC128, Seed1, Testpersonen3/4/10. Die Checkpoints
stammen aus dem abgeschlossenen Kapazitätsvergleich mit Lernratenfaktor1.

Fünf Eingabekontrollen:

- identity: unveränderte Sequenzen; Accuracy und Macro-F1 werden gegen
  die vorherigen Auswertungen mit denselben Masken geprüft.
- repeat_split: nach 50Prozent Paketverlust wird durch Wiederholen der
  verbliebenen Amplitudenvektoren die ursprüngliche Paketanzahl erreicht.
  Jeder ursprüngliche positive Restabstand wird gleichmäßig auf seine
  Kopien verteilt. Die letzte Kopie jedes Pakets liegt auf dessen echter
  Ankunftszeit. Dies verwendet die ankommende Amplitude bereits innerhalb
  des vorhergehenden Intervalls: eine diagnostische, teils akausale
  Eingabeveränderung, keine Rekonstruktion fehlender Messungen.
- repeat_zero: dieselben Wiederholungszahlen, aber der erste Aufruf eines
  Pakets erhält dessen ursprünglichen Restabstand, weitere Kopien erhalten
  delta_t0. Die echten Ankunftszeiten bleiben erhalten, zusätzliche
  Zustandsupdates finden gleichzeitig statt. Nullzeitupdates liegen
  außerhalb der üblichen positiven Paketabstände; dies begrenzt die Deutung.
- shuffle8/shuffle32: Amplituden werden deterministisch innerhalb von
  8-/32-Paketblöcken permutiert. Erstes und letztes Paket bleiben fest,
  Paketanzahl, Zeitgitter und gesamter Amplitudenmultisatz unverändert.
  Zeitabstände werden nicht mit den Amplituden mitverschoben. Eine feste
  Permutation je Aufnahme/Blockgröße (Seed101), identisch für alle Modelle.

Die Wiederholungszahlen werden gleichmäßig ganzzahlig über die erhaltenen
Pakete verteilt. Bei verlustfreien Aufnahmen wird die Paketanzahl verdoppelt,
um die grundsätzliche Reaktion auf zusätzliche Updates prüfen zu können.
Nach Verlust wird exakt die ursprüngliche Anzahl vor Verlust wiederhergestellt.
Die Dauer bleibt in beiden Varianten gleich; Amplitudenwerte und ihre
Reihenfolge bleiben bis auf direkte Wiederholungen unverändert.

Verlustbedingungen: ohne Zusatzverlust, 50Prozent iid, 50Prozent blockweise
(Blocklänge8). Je positive Bedingung Masken1..5 wie zuvor. Alle Modelle
erhalten tatsächlich dieselben veränderten Batches. Eine SHA256-Signatur
der Transformationsindizes und delta_t-Werte wird pro Bedingung gespeichert.
Vorprüfungen kontrollieren Werte, Ankunftszeitanker, Dauer, Länge,
Endpunkte, Permutationen und Determinismus. plan.json speichert Quell-,
Checkpoint-, Referenz- und Split-Prüfsummen; source_snapshot sichert Code.

Insgesamt495 Modellmetriken:3Modelle x3Personen x11Maskenbedingungen
x5Transformationen. Ergebnisse und Labels/IDs/Vorhersagen werden gespeichert.
results_summary.json/csv mittelt über Masken innerhalb einer Person, danach
gleich über die drei Personen. f1_change_vs_identity_pp bezieht sich auf
dieselbe Verlustbedingung ohne zusätzliche Transformation. Es gibt keine
Trainingswiederholungen und keine neuen Modellparameter.

Explorative Diagnose mit einem Trainings-Seed und drei ausgewählten Personen.
Keine Transformation isoliert allein einen Architekturmechanismus:
Wiederholungen ändern auch die Gewichtung in der Sequenzaggregation;
Shuffle ändert neben Ordnung auch die Amplituden-Zeit-Zuordnung. Blockgröße
ist in Paketen definiert, nicht in Sekunden. Aussagen über Kontinuität oder
allgemeine Überlegenheit lassen sich daraus allein nicht ableiten.

GPU-Worker laufen sequenziell pro Person mit höchstens28Prozent reservierbarem
GPU-Speicher und mindestens2GiB frei vor Start. Mindestens1GiB Plattenreserve.
STOP_AFTER_CURRENT stoppt zwischen Personen. Andere Trainings werden nicht
unterbrochen.

```bash
tail -f results/gjwifi/update_order_controls/e1_pilot_seed1/queue.log
tail -f results/gjwifi/update_order_controls/e1_pilot_seed1/subject_03.log
```

queue_status.json nennt den aktiven Worker. Jede abgeschlossene
Maskenbedingung wird im Personenprotokoll gemeldet.
