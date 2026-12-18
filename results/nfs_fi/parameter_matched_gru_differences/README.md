# GRU mit vergleichbarer Parameterzahl zum CfC

15 neue Trainingsläufe: Zielpersonen 1 bis 5, Seeds 10/11/12. Amplitudendifferenzen, identische Splits und Mean-Pooling wie im bisherigen Hauptvergleich.

## Architektur und Größe

Bisherige GRU: 64 Hidden Units, 51.914 Parameter. Neue GRU: 98 Hidden Units, 76.258 Parameter. CfC: 76.490 Parameter. Die GRU98 hat damit nur 232 Parameter bzw. 0,30 Prozent weniger als der CfC. Breite 98 ist die ganzzahlige GRU-Breite mit dem kleinsten Unterschied der Gesamtparameterzahl bei unveränderter restlicher Struktur. Auswahl ausschließlich anhand der Parameterzahl, nicht anhand von Ergebnissen.

Eingabe-MLP bleibt 118 -> 128 -> 64. GRU wird 64 -> 98; die erste nachfolgende Projektion wird von 64 -> 32 auf 98 -> 32 angepasst. Restlicher Kopf 32 -> 32 -> 10 bleibt unverändert. Gemeinsame Komponenten gleicher Dimension erhalten bei gleichem Seed dieselbe Initialisierung. Größere Rekurrenz und erste Projektion erhalten notwendigerweise andere Gewichte.

## Training

117 benachbarte Amplitudendifferenzen plus Nullkanal, erste Änderung null. Keine zusätzlichen Zeitmerkmale für die GRU, keine Z-Score-Normalisierung und keine Paketverlustaugmentation. 50 Epochen Vortraining, 200 Anpassung, bisherige GRU-Lernraten und Regularisierung: PT lr0,001/WD0,01; FT MLP lr0,003, GRU lr0,0009, WD0,001. Wie zuvor sind Projektions- und Klassifikationskopf während Anpassung eingefroren. Checkpointauswahl nach Validierungsverlust.

Vorhandene GRU64-, CfC-Echtzeit- und CfC-Konstantzeit-Ergebnisse werden als Referenzen wiederverwendet. Diese Untersuchung kontrolliert die Größe, keine neue gleich budgetierte Hyperparametersuche. Bekannte explorative Testdaten.

## Auswertung und Fortschritt

summary.json: Ergebnisse pro Person und Seed; Mittelwert und Stichprobenstandardabweichung innerhalb Person. Gesamtergebnis erst bei allen 15 abgeschlossenen Läufen, mit gleicher Gewichtung der fünf Personen. Gepaarte Unterschiede für identische Personen/Seeds; Seeds sind keine unabhängigen Personen.

queue_status.json verweist auf das aktuelle Epochenlog. queue.log protokolliert Start und Abschluss der Läufe. STOP_AFTER_CURRENT verhindert den nächsten Auftrag. Serieller GPU-Betrieb ab 3 GiB freiem VRAM, mindestens 1 GiB freier Plattenspeicher. Andere Trainings bleiben unberührt.
