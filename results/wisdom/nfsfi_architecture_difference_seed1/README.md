# NFS-Fi-Modellaufbau auf WISDOM-Amplitudendifferenzen

Dieser Pilot überträgt den NFS-Fi-Modellaufbau auf WISDOM.
Ein neuer Pilot mit Seed1, vier Varianten und unverändertem WISDOM-Differenzcache.

## Übernommener Aufbau

Es wird direkt `Model` aus `scripts/run_nfsfi_validation_comparison.py` verwendet,
das seinerseits den originalen `GRUClassifier` aus
`results/nfs_fi/official_demo/source/GRU_model.py` benutzt. Keine Nachbildung mit
vermuteten Aktivierungen oder Normierungsschichten.

```text
50 Differenzmerkmale pro Paket
  → Linear50→128 → ReLU → InstanceNorm → Dropout0,1
  → Linear128→64 → ReLU → InstanceNorm → Dropout0,1
  → eine rekurrente Schicht: GRU oder CfC
  → arithmetischer Mittelwert aller gültigen Zustände
  → Linear hidden→32 → ReLU → InstanceNorm → Dropout0,1
  → Linear32→32 → Linear32→6
```

Der CfC hat64 Zustände, Backbone128×1, LeCun-Tanh, Modus `default`, kein
Mixed-Memory. Beide CfC-Varianten sind identisch bis auf die Zeitwerte.
Kein RSSI, keine Phase, kein Zeit-Embedding und keine künstlichen Paketverluste.

Die Dimensionen ändern sich von118 auf50 Eingabemerkmale und von10 auf6 Klassen.
Die Quellaufrufe von InstanceNorm werden unverändert beibehalten. Bei den
Paketmatrizen B×T×F wird dadurch über die letzte Merkmalsachse je Paket normiert,
bei B×F nach dem Pooling über die jeweilige Merkmalszeile. Die Schichten haben
keine lernbaren Affinparameter oder laufenden Statistiken. Die in der Quelle
deklarierte GRU-interne Dropoutrate hat bei nur einer GRU-Schicht keine Wirkung;
die MLP-/Projektions-Dropoutschichten bleiben dagegen aktiv.

## Varianten und Parameter

| Variante | Rekurrente Zustände | Parameter | Zeitinput |
|---|---:|---:|---|
| GRU64 | 64 | 43.078 | keiner |
| GRU98 | 98 | 67.422 | keiner |
| CfC echt | 64 | 67.654 | native Sekundenabstände |
| CfC konstant | 64 | 67.654 | mittlerer Trainingsabstand |

GRU98 wird wie bei NFS-Fi als Größenkontrolle verwendet.98 ist auch nach der
Dimensionsanpassung die ganzzahlige Breite mit der nächsten Gesamtparameterzahl
zum CfC unter Breiten1–512. Diese Wahl erfolgt rechnerisch ohne Trainings- oder
Validierungsergebnisse.

Die geteilten MLP-Schichten, die letzte32→32-Projektion und der Klassifikator
starten über alle Varianten mit identischen Gewichten. Bei GRU98 muss die erste
Projektionsschicht98→32 statt64→32 sein. Die kompletten Ausgangsgewichte der
beiden CfCs sind exakt gleich. Die früheren70→35-WISDOM-Anfangsgewichte passen
nicht auf diese Architektur; es werden neue Seed1-Initialisierungen verwendet.
Es werden keine auf NFS-Fi gelernten Gewichte übertragen.

## Daten und Training

- Cache: `data/processed/wisdom/amplitude_difference_50x50`.
- Exakt dieselben50×50-Fenster:12.285 Training,1.365 Validierung.
- Erste Differenz null, dann benachbarte ursprüngliche Amplituden subtrahieren.
  Keine zusätzliche Standardisierung, keine Division durch Zeit.
- CfC echt: native Paketabstände in Sekunden. CfC konstant: mittlerer positiver
  Trainingsabstand, etwa0,006834s. Erster Abstand in beiden Varianten0.
- Seed1, Adam0,0003, Epsilon1e-7, kein Weight Decay, Batch8, maximal100 Epochen.
- Wie bisher: Validierungsverlust ab Epoche6, min_delta0,0001, Geduld10,
  Wiederherstellung der besten Gewichte. Kein Optimieren anhand der Testwerte.
- Neue Vorhersagen ausschließlich auf der bisherigen Validierung; keine neue
  Testauswertung. Die alten Zweischicht-Ergebnisse dienen als historische Referenz.

Es wird ausdrücklich nur der Modellaufbau übertragen. Das NFS-Fi-Verfahren mit
Vortraining auf Quellpersonen und anschließender Zielanpassung wird nicht
nachgebildet: Dafür müsste zunächst eine neue WISDOM-Domänenaufteilung definiert
werden. Auch dessen modellspezifische Lernraten/AdamW-Regulierung werden hier
nicht übernommen; die bisherigen WISDOM-Trainingseinstellungen bleiben erhalten.

## Prüfungen

[CPU-Vorprüfung](preflight.json): endliche Ausgaben und Gradienten für alle
Parameter, maskiertes Mean-Pooling unempfindlich gegenüber angehängten ungültigen
Paketen, gleiche geteilte Initialisierung, identische CfC-Ausgaben bei identischen
Gewichten und Zeitwerten. Vier Trainingsfenster, kein Modellfit.

[GPU-Vorprüfung](gpu_preflight.json): je Variante ein Batch mit acht Trainingsfenstern,
Vorwärtsrechnung und Backpropagation ohne Optimiererschritt. Keine Validierungs-
oder Testauswertung in dieser Vorprüfung. Alle Kontrollen bestanden.

Nach Training werden gespeicherte Validierungs-IDs und Labels verglichen,
Wahrscheinlichkeiten geprüft und Accuracy/Macro-F1 nachgerechnet. Referenzcode
und Runner stehen mit Hashes in [protocol.json](protocol.json) und als Kopien
unter `source_snapshot/`.

## Status und Aussagegrenzen

[Status](status.json) · [Ergebnisse](RESULTS.md) · [Queue-Prozess](process.json).
Die Varianten laufen sequenziell. Bei Bedarf wartet die Queue auf mindestens
2048MiB freien GPU-Speicher; pro Worker maximal25% des gesamten GPU-Speichers.
Andere Experimente werden nicht beendet.

Es ändern sich gegenüber dem alten WISDOM-Aufbau nicht nur das MLP, sondern
auch Rekurrenzbreite/-tiefe, Normierung, Dropout, Parameterzahl und Framework
(TensorFlow→PyTorch). Die GRU ersetzt außerdem das bisherige LSTM. Damit kann
eine Verbesserung nicht isoliert dem MLP zugeschrieben werden. Der neue direkte
GRU98/CfC-Vergleich kontrolliert die Parameterzahl weitgehend; der neue echte/
konstante CfC-Vergleich kontrolliert die Zeiteingabe.

Ein explorativer Seed mit bekannter Validierung und bisherigem Fenstersplit,
der Aufnahmen über Teilmengen verteilt. Das frühere globale Original-Clipping
bleibt erhalten. Keine allgemeine Generalisierungs- oder Signifikanzbehauptung.

Reproduktion in der vorhandenen NFS-Fi-PyTorch-Umgebung:

```bash
data/processed/wimans/env/bin/python scripts/run_wisdom_nfsfi_architecture.py --prepare-only
data/processed/wimans/env/bin/python scripts/run_wisdom_nfsfi_architecture.py
```

Sperrdatei verhindert Doppelstarts. Abgeschlossene Varianten werden geprüft
wiederverwendet; begonnene unvollständige Trainingshistorien nicht überschrieben.
`STOP_AFTER_CURRENT` im Ergebnisordner stoppt zwischen Läufen.
