# Ergänzung zum Nachtlauf: GRU und CfC ohne Zeit-Embedding

Sechs zusätzliche Läufe, Zielperson 1, Seeds 10/11/12, jeweils GRU und CfC
mit Mean Pooling. Genau 50 PT- und 200 FT-Epochen und dieselben festen Splits
und modellabhängigen Hyperparameter wie im regulären Nachtlauf.

Alle 16 Zeit-Embeddingkanäle werden an gültigen Paketen auf null gesetzt.
Die Eingabedimension 370 und Parameterzahlen bleiben unverändert, die anderen
354 Signalmerkmale bleiben exakt erhalten. Padding bleibt -1. Der CfC erhält
weiter die echten direkten Zeitabstände; die GRU ignoriert diesen separaten
Eingang und erhält damit keine explizite variable Zeitinformation mehr.
Sequenzlängen und zeitliche Signaldynamik bleiben erhalten.

Die Modelle werden vollständig neu trainiert. Dies ist eine andere Bedingung
als `constant_all` im ursprünglichen Nachtlauf: Dort ist auch der direkte
CfC-Zeitabstand konstant, hier bleibt er nativ. Die Embeddingmerkmale hier
sind null statt eines künstlichen Sinus-/Kosinusmusters.

Die Queue wartet mittels exklusivem Dateilock bis zum Ende von
`../overnight_mean_time`. Kein laufendes Training wird unterbrochen und keine
zweite GPU-Trainingsqueue parallel gestartet. Bei explizitem Stop oder Abbruch
der ursprünglichen Queue startet diese Folgequeue nicht automatisch weiter.

Auswertung in `summary.json`: absolute Testmetriken, Mittelwert und
Stichprobenstandardabweichung über Seeds, gepaarte Differenzen zu den nativen
Embedding-Läufen derselben Seeds. Checkpoints werden weiterhin ausschließlich
über Validierungsverluste gewählt. Das Zieltestset wird erst danach ausgewertet.

```bash
cat results/nfs_fi/overnight_no_embedding/queue_status.json
tail -f results/nfs_fi/overnight_no_embedding/queue.log
```

Ein eigenes `STOP_AFTER_CURRENT` verhindert weitere Starts dieser Folgequeue.
Die ursprüngliche Queue hat ihre eigene Stop-Datei. `preflight.json` dokumentiert
die Prüfung unveränderter direkter Abstände, Signalmerkmale und Padding sowie
die Regression der bestehenden Zeitkontrollen.

Einschränkungen wie bisher: eine Zielperson, explorativ bereits betrachteter
Test, offizielle Domain-Normalisierung vor dem Split. Ein Vergleich der GRU
ohne Embedding mit CfC ohne Embedding ändert sowohl Architektur als auch
direkten Zeitzugriff. Die gepaarten Vergleiche innerhalb einer Architektur
isolieren die Entfernung der 16 expliziten Zeit-Embeddingmerkmale.
