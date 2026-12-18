# CommCSI-HAR: Verfügbarkeit und Vorbereitung

Prüfstand: 10. November 2026. Phase 1 abgeschlossen; Phasen 2–5 warten auf Originalmessdaten. Es wurden keine Ersatzdaten, Trainingsläufe oder Abbildungen erzeugt. Bestehende Experimente bleiben unverändert.

## Verfügbarkeit

**Ein öffentlich zugänglicher Download der Originalmessdaten konnte in den geprüften offiziellen Quellen nicht gefunden werden.** Das ist keine Aussage, dass die Daten grundsätzlich nicht erhältlich sind.

Geprüft wurden das [offizielle Repository](https://github.com/nesl/FuseFi), sein vollständiger rekursiver Dateibaum, README, Projektseiten-Quelltext `docs/index.md`, sämtliche vier Python-Quelldateien, Releases, Issues und das [Paper v2](https://arxiv.org/html/2512.22143v2). Ergänzend wurde nach `CommCSI-HAR download dataset` gesucht. Der Repository-Stand ist `b69e93062aa0d6e9a424876423df8a0cb77e3ee5`; die maschinenlesbaren Prüfbefunde stehen in `availability.json`.

Der Baum enthält Code, Umgebungsdateien und die Projektwebsite mit drei JPG-Illustrationen, aber keine `.mat`-Messdateien, Datenarchive, MATLAB-Sanitization-Skripte oder Split-Manifeste. README und Projektseite verlinken Paper und Code, keinen Datendownload. Die GitHub-API liefert für Releases und Issues jeweils eine leere Liste. Die Fehlermeldung des Readers verweist auf einen „Data section“ der README; ein solcher Abschnitt fehlt im geprüften Stand. Die Projektwebsite ist daher ebenfalls keine belegte Bezugsquelle für Daten.

Lokal wurden `data/raw`, die Projektdateiliste und Verweise in README, `src`, `configs` und `scripts` geprüft: kein CommCSI-/FuseFi-Bestand gefunden. Vorhandene Rohdatenverzeichnisse gehören zu EHUNAM, GJWiFi, NFS-Fi, WiMANS und WiSDom. Es wurden keine vorhandenen fremden Messdateien als CommCSI interpretiert.

## Angaben aus der Veröffentlichung

Das [Paper v2, Abschnitte V-A1 und V-B](https://arxiv.org/html/2512.22143v2#S5), nennt acht Personen (vier weiblich, vier männlich), sechs Aktivitäten und eine Büroumgebung: ungefähr 4 × 4 m Messbereich in einem ungefähr 10 × 15 m Büro, feste Messpositionen. Aktivitäten: Gehen, Laufen, Boxen, Händewinken, Sitzen und Armkreisen. Pro Person/Aktivität: zwei Minuten; insgesamt 96 Minuten, 48 Aufnahmen und 1.440 nicht überlappende Viersekundensegmente. Mehrere Raumdomänen sind nicht dokumentiert. Zwei Raspberry-Pi-Sniffer erfassen 2,4 und 5 GHz; NTP synchronisiert auf Millisekundenebene.

Der veröffentlichte Split mischt Personen zufällig auf Segmentebene: 80 % Train/Validation, 20 % Test; davon nochmals 80/20 Train/Validation, also nominell 64/16/20 insgesamt. Fünf Seeds werden gemittelt. Die konkreten Segmentzuordnungen sind ohne Daten nicht prüfbar.

Der Vergleich 88,1 % FuseFi gegen 77,8 % LSTM betrifft **CommCSI-HAR\***: 52 Subcarrier aus QoS-Datenpaketen im 5-GHz-Band ([V-A1 und V-D1](https://arxiv.org/html/2512.22143v2#S5)). Das ist eine Einschränkung der Eingangsquellen, nicht nachweislich eine kleinere Anzahl Segmente. Diese Architekturgegenüberstellung isoliert den Nutzen von Δt nicht.

## Datenvertrag des offiziellen Readers

Quelle: [`src/testbed_dataset.py`](https://github.com/nesl/FuseFi/blob/b69e93062aa0d6e9a424876423df8a0cb77e3ee5/src/testbed_dataset.py).

Eine MATLAB-Datei entspricht laut Reader einem bereits offline aufbereiteten Viersekundensegment. Der Reader liest Amplituden als zweidimensionale Arrays mit Paketachse zuerst. Für jede Kombination aus `n ∈ {1,2}` und `s ∈ {0,1,2}` erwartet er:

```text
Node{n}_csis_NSS{s}         Form: Pakete × Subcarrier
Node{n}_timestamps_NSS{s}   nach flatten(): ein Zeitwert pro Paket
```

Jeder der sechs Code-Datenströme besitzt seine eigene Zeitachse und möglicherweise eine andere Paketanzahl. Die Bezeichnung `NSS` im Code allein belegt nicht, dass dies sechs unabhängige physische Antennenkanäle sind; PHY-/Cluster-Zuordnung und Paketidentität sind mit den Autoren zu klären.

Der Reader behandelt Node 1 als Breitbandknoten: NSS1/NSS2 bis 208 Subcarrier; NSS0 und sämtliche Node-2-Ströme bis 52. Dies ist ein **Codevertrag**, keine an Messdateien bestätigte Form. Die Standardkonfiguration schaltet außerdem fest hinterlegte Subcarrierlisten ein. Deren Ableitung aus ausschließlich Trainingsdaten ist im Repository nicht nachgewiesen; im eigenen Versuch zunächst ohne diese Auswahl arbeiten oder nur auf Training neu bestimmen.

Labels entstehen ausschließlich aus den Verzeichnisnamen in dieser Reihenfolge:

```text
walking=0, running=1, boxing=2,
wavinghands=3, sitting=4, circlingarm=5
```

Person, Aufnahme-ID, Aufnahmebeginn und Segmentoffset werden nicht ausgelesen. Diese Metadaten müssen separat geliefert oder aus einer dokumentierten Dateinamenskonvention abgeleitet werden. Der Reader prüft weder Monotonie noch Duplikate, Endlichkeit oder Übereinstimmung der Arraylängen ausdrücklich.

## Zeiteinheit und Zusammenführung

Quelle: [`src/utils.py`](https://github.com/nesl/FuseFi/blob/b69e93062aa0d6e9a424876423df8a0cb77e3ee5/src/utils.py), insbesondere `_filter_bursty`, `testbed_variable_time_collate_fn` und `_time_normalize_raindrop`.

Der Code **erwartet Sekunden**: `BURSTY_INTERVAL = 0.01` ist ausdrücklich in Sekunden beschrieben; Viersekunden-Zeitachsen werden anschließend durch `4.0` geteilt. Der Reader selbst konvertiert keine Einheit. Das spricht für segmentrelative Sekunden in den MAT-Dateien, bestätigt aber weder deren tatsächliche Einheit noch ihre Zeitbasis. Ohne Dateien oder Exportdokumentation bleiben Auflösung, Ursprung, Uhrkorrekturen und physikalische Plausibilität ungeprüft. Die Modellzeit nach Division ist dimensionslos; sie darf nicht als Sekunden ausgegeben werden.

Die Verarbeitung erfolgt so:

1. Jeder Strom wird nach seinem Abstand zum **zuletzt behaltenen** Paket gefiltert: Abstände unter 0,01 s werden entfernt. Die Funktion sortiert nicht vorher und prüft ihre Annahme aufsteigender Zeitwerte nicht.
2. Alle verbliebenen Zeitwerte werden mit `torch.unique(..., sorted=True)` zu einer gemeinsamen Ereigniszeitachse vereinigt. Werte werden per `searchsorted` eingetragen; fehlende Merkmale bleiben null und erhalten eine Maske. Es findet hier keine lineare Interpolation statt.
3. NSS0 und NSS1 eines Knotens schreiben absichtlich in teilweise überlappende Merkmalsblöcke; bei Zeitkollisionen kann die spätere Zuweisung frühere Werte überschreiben. Diese Konstruktion nicht ungeprüft übernehmen.
4. Nach Padding werden Zeitstempel durch vier geteilt. Bei aktivierter Eingangsnormalisierung folgt zusätzlich eine Division durch das Maximum der bereits skalierten Trainingszeitwerte. Mittelwerte und Standardabweichungen der CSI werden nur aus beobachteten Trainingswerten bestimmt.

Die Umwandlung der Zeitwerte nach Float32 findet schon vor Vereinigung und Differenzbildung statt. Für die eigene Analyse zuerst Originalwerte in Float64 behalten und gegebenenfalls einen dokumentierten gemeinsamen Ursprung abziehen. Große absolute Zeitwerte könnten sonst feine Abstände verlieren. Ohne Originaldateien lässt sich dieser Fall nicht bewerten.

Insbesondere würde ein Aufruf der offiziellen Collate-Funktion die für Phase 2 interessanten kurzen Abstände bereits entfernen. Falls die angebotenen MAT-Dateien schon offline ausgedünnt wurden, lassen sich ursprüngliche Mikrobursts daraus nicht rekonstruieren. Benötigt werden daher möglichst auch Zeitstempel vor Burst-Filtering und ein Verarbeitungsprotokoll.

## Vorverarbeitung und Split: Grenzen der Reproduktion

Die [README](https://github.com/nesl/FuseFi/blob/b69e93062aa0d6e9a424876423df8a0cb77e3ee5/README.md) beschreibt vorgelagerte MATLAB-Schritte: PHY-Gruppierung, Amplitudennormalisierung, Waveform-Ausrichtung, Burst-Entfernung und optionale Subcarrier-Auswahl. Der Python-Code ersetzt diese fehlende Offline-Pipeline nicht. Bereits normalisierte Daten dürfen nicht ohne Prüfung erneut genauso normalisiert werden.

`get_testbed_irregular_ts_csi` erwartet unter `--data-root` folgenden Pfad:

```text
csis_l2norm_normal_validsubcarriers_alignedNss01_Nss2_syncedNodes_segmented_stichNodesNSSs_splitDatasets/
  node12/
    trainval/<activity>/*.mat
    test/<activity>/*.mat
```

Der äußere Split wird aus diesen Ordnern übernommen. Nur Train/Validation wird mit `train_test_split(train_size=0.8, random_state=42, shuffle=True)` erzeugt; eine Stratifizierung ist dort nicht angegeben. Die Trainingsseeds ändern diesen inneren Split nicht. Ohne äußeres Manifest ist der Paper-Split nicht exakt reproduzierbar. Der Standardaufruf verarbeitet alle sechs Ströme; eine dokumentierte Konstruktion der QoS-only-Teilmenge für den LSTM-Vergleich fehlt.

Weitere relevante Befunde aus [`tanenc_classification.py`](https://github.com/nesl/FuseFi/blob/b69e93062aa0d6e9a424876423df8a0cb77e3ee5/src/tanenc_classification.py): Standardseeds 42–46, 150 Epochen, Batchgröße 64, Lernrate 0,001; tatsächlich AdamW mit Weight Decay 0,01. Es werden mehrere Auswahlmetriken einschließlich maximaler Testaccuracy protokolliert. Für eigene Läufe den Checkpoint ausschließlich anhand der Validation auswählen und erst danach den Test auswerten. Die ausgegebene „Early stopping“-Stelle beendet das Training nicht. Trotz sechs Aktivitäten verwendet der offizielle Code sieben Logits; im eigenen Vergleich sechs verwenden. Das Paper nennt Adam, der Code AdamW: für Reproduktionsaussagen explizit unterscheiden.

## Was zur Fortsetzung fehlt

Voraussichtlicher Ansprechpartner ist das Autorenteam Gaofeng Dong, Kang Yang und Mani Srivastava am UCLA NESL; das [Paper](https://arxiv.org/abs/2512.22143) und das [offizielle Repository](https://github.com/nesl/FuseFi) sind die belegten Kontakt-Ausgangspunkte. Eine Bereitstellung auf Anfrage ist **nicht bestätigt**. Es wurde keine Nachricht versendet.

Eine Datenanfrage sollte konkret umfassen:

- Originales CommCSI-HAR mit CSI und nativen Paketzeitstempeln, möglichst vor Burst-Entfernung, sowie die vom Reader erwarteten aufbereiteten MAT-Segmente.
- Zeitstempel-Einheit, Ursprung, Auflösung, NTP-Behandlung und Zuordnung Node/NSS zu Band, PHY und Pakettyp.
- Personen-, Aufnahme- und Segment-IDs, Segmentoffsets, originale Trainval/Test-Zuordnung sowie gegebenenfalls LOSO-Manifeste.
- Die konkrete CommCSI-HAR\*-Teilmenge beziehungsweise QoS-/Frame-Metadaten und Extraktionscode. Ein Abschneiden auf 52 Spalten stellt noch keine QoS-only-Auswahl her.
- MATLAB-Aufbereitung und Herkunft der festen Subcarrierlisten; Nutzungsbedingungen und Prüfsummen.

Ohne Personen-/Aufnahmezuordnung kann weder Aufnahmeüberschneidung sicher ausgeschlossen noch eine nach Aufnahmen gruppierte Evaluation zuverlässig aufgebaut werden.

## Projektprüfung und kurzer Implementierungsplan

Dieser Abschnitt ist eine Planung, keine implementierte Experimentpipeline. Wiederverwendbar sind:

| Bestandteil | Bestehender Pfad | Nutzen |
|---|---|---|
| GRU | `src/models/baseline_rnn.py` | ignoriert Δt; unterstützt variable Längen |
| CfC | `src/models/cfc.py` | übergibt Δt explizit je Schritt; maskiert Padding |
| Gemeinsamer Encoder | `src/models/encoders/csi_mlp.py` | erhält die Paketachse |
| Zusammensetzung | `src/models/encoder_temporal.py` | erhält Δt und Längen unverändert |
| Training und Metriken | `src/training/`, `src/experiments/` | vor Anbindung auf Datensatzannahmen prüfen |
| NFS-Fi-Stil | `src/visualization/common.py`, `src/visualization/nfs_fi/overview.py` | gemeinsame Farben, PDF-Export |

Nach tatsächlichem Dateneingang:

1. Eigenen Bereich `src/data/commcsi_har/` anlegen. Einheiten und MAT-Vertrag validieren, Datei-/Aufnahme-Manifest mit Prüfsummen speichern. Vor Sortierung oder Bereinigung Monotonie, doppelte Zeitwerte, Paketanzahlen und Zeitauflösung je Strom protokollieren. Statistik und PDF-Grafiken aus unveränderten Zeitachsen erzeugen; gefilterte Daten separat kennzeichnen. Einheiten beispielsweise „Δt in ms“.
2. Zunächst einen einzelnen fest definierten 5-GHz-Strom mit nativen Ereigniszeitpunkten vorsehen. Dies vermeidet Mehrstrom-Imputation und zusätzliche Clock-Offsets. Die konkrete Wahl nach Datenprüfung anhand der dokumentierten PHY-Zuordnung und Trainingsabdeckung festlegen; Testleistung dafür nicht verwenden. Ein einzelner Strom ist nicht automatisch CommCSI-HAR\* und reproduziert weder die volle Bandfusion noch zwingend die Paper-Baseline. Mehrstromfusion später gesondert mit expliziter Konflikt-/Maskenregel evaluieren.
3. Offizielles Manifest für einen Vergleich nach Paper-Protokoll übernehmen, sofern verfügbar. Zusätzlich eine nach vollständigen Aufnahmen gruppierte Robustheitsauswertung planen: nicht überlappende Nachbarsegmente derselben Aufnahme bleiben im Paper-Protokoll abhängig. Beide Protokolle getrennt berichten. Falls Gruppierung nicht möglich ist, diese Einschränkung festhalten und keinen leckagefreien Split behaupten.
4. Konfiguration unter `configs/commcsi_har/` und Runner unter `src/experiments/commcsi_har/` erstellen. Vorgesehene Seeds: 42, 43, 44, 45, 46. GRU/CfC bekommen identische Merkmale, Encoder und linearen Sechsklassenkopf. Für einen exakt identischen Kopf gleiche rekurrente Ausgabedimension verwenden; Parameterbudget möglichst über CfC-Backbone-Optionen angleichen und Restdifferenz offen berichten. Beide CfC-Varianten erhalten identische Initialgewichte, Batches und Trainingsregeln.
5. Δt aus den Float64-Originalzeiten in Sekunden berechnen. Erste Aktualisierung bei beiden CfCs mit Δt₀=0; danach echte Differenzen beziehungsweise den Median positiver Trainingsintervalle verwenden. Duplikate vorab mit dokumentierter Regel behandeln; keine stillschweigende Ersetzung durch positive Mindestwerte. Gemeinsamer Zeitskalierungsfaktor zunächst 1; jede Anpassung nur auf Train/Validation und identisch für beide CfCs. Konstantvariante erhält keine echten Zeiten über Encoder, Merkmale oder andere Nebenwege.
6. Normalisierung nur auf Training fitten. Identische Optimierung und Validationsauswahl; Accuracy, Macro-F1, Parameterzahl und Laufzeiten je Seed in CSV/JSON speichern. Hauptauswertung: gepaarte Differenz CfC echt minus CfC konstant je Seed, zusätzlich Mittelwert und Stichprobenstandardabweichung. Zusammenhang mit Unregelmäßigkeit über vorab definierte, auf Training festgelegte Gruppen untersuchen. NFS-Fi-/GJWiFi-Vergleiche erst anhand tatsächlich vorliegender Resultate interpretieren.

Konkrete Architekturgrößen und weitere Hyperparameter werden erst nach Kenntnis der Daten festgelegt. Bis dahin gibt es bewusst keine ausführbare Trainingskonfiguration und keine behaupteten experimentellen Ergebnisse.
