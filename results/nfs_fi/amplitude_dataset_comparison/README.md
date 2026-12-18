# Amplitudenvergleich: NFS-Fi, EHUNAM, WISDOM und GJWiFi

Explorative Analyse vorhandener Trainings- und Validierungsdaten, keine neuen neuronalen Trainingsläufe oder Testauswertungen. Die NFS-Fi-Laderprüfung liest vollständige MAT-Dateien; Testfenster fließen weder in Statistik noch Klassifikator ein.

## Aufteilungen

- **NFS-Fi:** Quelltraining4710/Quellvalidierung543 aus Domänen2–5; Zielperson1 Training240/Validierung60. Diagramme der Zeit-/Signalverteilungen nutzen die60 Zielfenster. Die gemeinsame Analyseskala stammt ausschließlich aus Quelltrainingspaketen. Einfache Klassifikatoren werden getrennt auf Quelle bzw. Ziel trainiert.
- **EHUNAM:** bestehender Fold mit Testperson f; nur11064 Trainings- und2762 Validierungsfenster, Testperson f ausgeschlossen. Ganze Aufnahmegruppen zwischen Training und Validierung getrennt.241 Amplitudenkanäle.
- **WISDOM:** bestehende50x50-Codeaufbereitung,12285 Training/1365 Validierung. Zufälliger Fenstersplit, Fenster derselben Aufnahmen können in beiden Teilmengen liegen.
- **GJWiFi E1:** Fold mit Testperson01; nur8347 Training/2093 Validierung der übrigen Personen.90 Kanäle. Die1922 Validierungsfenster mit nativen Zeitstempeln gehen in die Paketabstands-/Zeitänderungskorrelation ein;171 mit rekonstruierten Zeiten nur in andere Fensterstatistiken.

## Was unterscheidet NFS-Fi in dieser Analyse?

| Kennzahl (Median) | NFS-Fi Ziel1 | EHUNAM | WISDOM | GJWiFi E1 |
|---|---:|---:|---:|---:|
| Pakete je Fenster |78|1010|50|315|
| Dauer in s |1,931|0,998|0,318|0,997|
| Positiver Paketabstand in ms |10,50|0,835|2,376|3,125|
| Lag-1-Korrelation Amplitude |0,744|0,682|0,136|0,682|
| Lag-1-Korrelation Differenz |−0,232|−0,364|−0,461|−0,476|

NFS-Fi umfasst in der betrachteten Zielvalidierung relativ lange, aber paketarme Sequenzen. Die Paketanzahl ist damit beispielsweise viel kleiner als bei EHUNAM. Das verändert die Anzahl rekurrenter Aktualisierungen, aber auch Sampling und Informationsgehalt; der isolierte Einfluss der Sequenzlänge auf CfC/GRU ist hiermit nicht nachgewiesen.

Die NFS-Fi-Amplituden sind aufeinanderfolgend relativ ähnlich. Ihre Differenzen besitzen weniger negative Lag-1-Korrelation als die anderen betrachteten Daten. Negative Korrelation kann schon durch Differenzbildung selbst entstehen, etwa beim Differenzieren unkorrelierten Rauschens. Das beweist weder Rauschen noch einen bestimmten neuronalen Mechanismus. Lag-Korrelation ist über Paketindex definiert, nicht bei gleichem physikalischem Zeitabstand.

Der Zusammenhang von tatsächlichem Abstand und RMS-Amplitudenänderung ist bei NFS-Fi stärker: gepooltes Spearman-rho0,507; EHUNAM0,130, WISDOM0,087, GJWiFi0,004. Median innerhalb der Fenster:0,513 /0,080 /0,087 /0,016. Dimensionlose Änderungen verwenden kanalweise Quell-/Trainings-SD. Deskriptive Korrelation ohne Unabhängigkeitsannahme oder Signifikanztest. Ein Zusammenhang mit der Schrittgröße beweist keinen zusätzlichen Nutzen zur Aktivitätsklassifikation.

## Einfache Klassifikatoren

Fester ExtraTrees-Klassifikator (128 Bäume, min_leaf2, sqrt, balanced, Seed42), keine Anpassung von Hyperparametern. Eingabe entweder Kanalmittelwerte/SD der Amplitude oder Kanalmittelwerte/SD der benachbarten Differenzen. Keine rekurrente Verarbeitung und kein vollständiger Sequenzverlauf; Differenzbildung selbst nutzt aber die lokale Paketreihenfolge. Für die Differenzstatistik wird nur über tatsächliche benachbarte Änderungen gemittelt, nicht über den künstlichen Anfangsnullvektor der neuronalen Eingabe.

| Validierungs-Macro-F1 | Amplitudenmittelwert+SD | Differenzmittelwert+SD |
|---|---:|---:|
| NFS-Fi Quellvalidierung |95,86 %|90,37 %|
| NFS-Fi Ziel1, Training auf Ziel1 |91,66 %|86,26 %|
| EHUNAM |26,21 %|19,16 %|
| WISDOM |90,36 %|45,45 %|
| GJWiFi E1 |65,48 %|70,37 %|

Bei NFS-Fi bleibt somit nach Entfernung des absoluten Niveaus viel Klasseninformation in aggregierten Änderungen erhalten. Dies ist ein plausibler Kontext für gute CfC-Ergebnisse, erklärt jedoch nicht isoliert seinen Vorsprung vor der GRU. Auch GJWiFi besitzt informative Differenzstatistiken.

NFS-Fi hat außerdem einen starken Domänenwechsel: Amplitudenmittelwert+SD auf Quelltraining gelernt erreicht auf Ziel1 nur2,08 % Macro-F1, nach Lernen auf240 Zielaufnahmen dagegen91,66 %. Die gute Zielprobe ist keine personenunabhängige Generalisierung.

## Vorverarbeitung und Grenzen

Absolute Amplitudenhöhen lassen sich nicht direkt vergleichen:

- NFS-Fi: veröffentlichte, domänenskalierte Amplitude des konjugierten Produkts zweier CSI-Streams. Es handelt sich nicht um unverarbeitete Einzelantennen-CSI-Amplitude.
- EHUNAM: gespeicherte Amplituden abs(CSI), technisch ausgewählte241 aktive Kanäle; Diagnosen standardisieren ausschließlich anhand Trainingspaketen.
- WISDOM: veröffentlichte50x50-Implementierung mit deren Kanalauswahl und Clipping; bekannte Bestimmung der ursprünglichen Clippinggrenze vor dem Split bleibt bestehen.
- GJWiFi: Hampel-gefilterte Amplituden und die bestehende Aufnahme-MinMax-Skalierung, inklusive ihrer bekannten Nutzung vollständiger Aufnahmebereiche.

Andere Hardware, Frequenzen, Kanalzahlen, Klassen (NFS-Fi10, übrige6), Aufgaben, Fensterlängen und Splits. Die Macro-F1-Werte sind deshalb kein kontrolliertes Ranking der Datensatzschwierigkeit. Einfache Amplitudenstatistiken können Aktivität, Aufnahmebedingungen und Personen-/Ortsmerkmale enthalten. Insbesondere WISDOMs zufälliger Fenstersplit erleichtert aufnahmebezogene Wiedererkennung. NFS-Fi Zielvalidierung besteht nur aus60 Fenstern.

Der Plot rechts normiert für den Formvergleich jede dargestellte Aufnahme und jeden Kanal auf Mittelwert0/SD1; dies ist nur eine Darstellung und kein neues Training. Die drei Kanäle werden ohne Modellergebnisse anhand Trainingsvariation gewählt; NFS-Fi übernimmt dieselben Kanäle und dieselbe Gehaufnahme wie die bisherigen Abbildungen. Keine Frequenzgleichsetzung zwischen Datensätzen.

Für Lag-1-Korrelation sind mindestens drei Werte erforderlich; für Differenz-Lag daher mindestens vier Pakete. Zu kurze/konstante Fenster bleiben in anderen Analysen enthalten, aber nicht in undefinierten Korrelationswerten. Gültige EHUNAM-Fenster mit nur zwei oder drei Paketen wurden nicht als fehlerhaft verworfen. Nullabstände würden nur aus positiven Abstandskennzahlen ausgeschlossen; Anzahl ist in statistics.json vermerkt.

## Dateien und Reproduktion

PDFs unter figures/nfs_fi/amplitude_dataset_comparison: walking_amplitudes.pdf, sampling_and_dynamics.pdf, static_amplitude_information.pdf. Nur PDF,16 cm Breite, Computer Modern Roman12 pt, Einheiten mit „in“.

- dataset_summary.csv: kompakte vergleichende Kennzahlen.
- static_probes.csv: alle einfachen Klassifikator-Ergebnisse, inklusive reiner Zeitmerkmale.
- statistics.json: Verteilungen, Fensteranzahlen, Kanäle, Beispiel-IDs.
- *_features.npz: kompakte abgeleitete Merkmale; keine Rohkopien.
- provenance.json: Quellen, Hashes und Methodengrenzen.

Reproduktion: data/processed/wimans/env/bin/python scripts/compare_nfsfi_amplitude_datasets.py
