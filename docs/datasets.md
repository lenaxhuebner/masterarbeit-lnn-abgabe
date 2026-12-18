# Datensätze herunterladen und aufbereiten

Diese Anleitung beschreibt die Beschaffung und Aufbereitung der Datensätze
für die dokumentierten Experimente. Sie nennt die verwendeten Teilmengen,
die erwarteten Dateipfade und die erforderlichen Verarbeitungsschritte.

## Voraussetzungen

Alle Befehle werden aus der Projektwurzel ausgeführt. `python` bezeichnet den
Interpreter der passenden Umgebung: die [Hauptumgebung](environments.md) für
EHUNAM, GJWiFi und eigene PyTorch-Adapter; eine separate TensorFlow-Umgebung für
WISDOM. Die historischen WiMANS- und NFS-Fi-Referenzen benötigen die in ihren
Protokollen genannten Versionen. Viele Queues verwenden Bash, `fcntl` und
Linux-Interpreterpfade und benötigen Linux bzw. eine passende WSL-Umgebung.

Downloadarchive, entpackte Rohdaten und Verarbeitungscaches benötigen freien
Speicher auf einer Arbeitsplatte. Der Umfang hängt von der gewählten Teilmenge
und der Merkmalsdarstellung ab.

Die mitgelieferten `data/manifests/`, Splitdateien unter `results/`, Inventare,
Datenrevisionen und Prüfsummen gehören zur Reproduktion und sollten erhalten
bleiben. Vorhandene Splits nicht neu erzeugen oder historische Ergebnisse
überschreiben. Splitbefehle unten nur bei fehlenden Indizes ausführen oder für
bewusst neue Versuche mit getrennten Ausgabepfaden verwenden.

## Quellen und verwendete Teilmengen

| Datensatz | Downloadquelle | Verwendete Auswahl |
|---|---|---|
| Toy | Eigene Generatoren unter `src/data/toy/` | Synthetische Zeitreihen; kein externer Download |
| EHUNAM | [Figshare-DOI](https://doi.org/10.6084/m9.figshare.28541225), [Autorenrepository](https://github.com/GuillermoDiazSM/EHUNAM-dataset) | HAR; zentraler LOSO-Vergleich mit unregelmäßigen MC1-Sets 05/06 und Einzelaktivitäten W, S, J, T, G, F |
| GJWiFi | [Mendeley Data](https://data.mendeley.com/datasets/v38wjmz6f6/2), [Versionsübersicht](https://data.mendeley.com/datasets/compare/v38wjmz6f6) | 30 Personen in drei Umgebungen; E1-Versuche mit Personen 1–10 |
| WISDOM | [Projektseite mit Datenlink](https://sense.cse.iitm.ac.in/wisdom/), [Autorencode](https://github.com/senselab-iitm/wisdom) | HAR-Rohlogs; Original-RNN-Auswahl von 18 Dateien aus Lab, Corridor und Parking |
| NFS-Fi | [Autorenrepository](https://github.com/DeepWiSe888/NFS-Fi), [Hugging Face](https://huggingface.co/datasets/MadFrogL/NFS-Fi_A_Wi-Fi_Near-Field_Sensing_Dataset_for_Multi-Person_Activity_Recognition) | Offizielle verarbeitete Domänen 1–5; für eigene zeitbewusste Vergleiche zusätzlich Rohdomänen 1–5 |
| WiMANS | [Kaggle](https://www.kaggle.com/datasets/shuokanghuang/wimans), [Autorencode](https://github.com/huangshk/WiMANS) | Classroom, 5 GHz, 0–5 Personen; 1.881 Amplitudenexports und für native Zeitfolgen passende Roh-MATs |

## Originalcode und Verknüpfungen

Revisionen und Prüfsummen stehen in
[`third_party/UPSTREAM.json`](../third_party/UPSTREAM.json). WISDOM und WiMANS
werden vor der Datenaufbereitung nach der [Bezuganleitung](reference_sources.md)
separat eingerichtet; ihre Originaldateien sind nicht mitgeliefert. Einige Skripte
benötigen Originalcode über historische Pfade:

| Erwartetes Verzeichnis | Inhalt aus |
|---|---|
| `data/raw/wimans/upstream/` | Separat bezogener WiMANS-Checkout; lokale Kopie gemäß Bezuganleitung |
| `results/nfs_fi/official_demo/source/` | `third_party/nfs_fi/` |
| `results/dataset_search/after_wimans/round3/WISDOM/scripts/` | Separat bezogene WISDOM-Skripte; lokale Kopie gemäß Bezuganleitung |

In Windows-Checkouts können symbolische Links als kleine Textdateien mit einem
relativen Zielpfad vorliegen. Diese sind keine nutzbaren Codeverzeichnisse.
Einen Checkout mit funktionierenden Links verwenden oder in einer separaten
Arbeitskopie den jeweiligen Textplatzhalter durch eine Verzeichniskopie des
rechts genannten Inhalts ersetzen. Zielname und Pfad müssen links entsprechen.
Auch verknüpfte `splits.json`-Dateien müssen lesbaren JSON-Inhalt liefern;
ihre gemeinsamen Originale stehen unter
`data/manifests/nfs_fi/official_demo_fixed_splits/`. Weitere Zuordnungen:
[Originalcode-Anleitung](../third_party/README.md).

## Toy

Die 25 synthetischen Datensatzarchive liegen unter `data/processed/toy/`.
Der Standarddatensatz kann mit folgendem Befehl erzeugt werden:

```sh
python -m src.data.toy.generate
```

Ausgabe: `data/processed/toy/toy_dataset.npz`. Ein Standardaufruf ersetzt nicht
alle Varianten. Weitere Generatoren und Parameter: [Toy-Anleitung](toy_usage.md).

## EHUNAM

**Download und Ablage:** Auf Figshare `EHUNAM.zip` herunterladen. `Summary.xlsx`
oder `Summary.mat` helfen bei der Auswahl der Aufnahmen. Das Autorenrepository
nennt für das vollständige ZIP ungefähr 78 GB; entpackte Dateien benötigen
zusätzlichen Platz. Hier gibt es keinen eigenen EHUNAM-Downloader.

Die benötigten HAR-MATs mit unveränderten Dateinamen unmittelbar hier ablegen:

```text
data/raw/ehunam/regular/      MC1_01A_...mat und MC1_02A_...mat
data/raw/ehunam/irregular/    übrige benötigte MC1-HAR-Aufnahmen
```

Für den zentralen Vergleich gilt die konkrete Dateiliste in
[`har_irregular_single_label_sets_05_06.csv`](../data/manifests/ehunam/har_irregular_single_label_sets_05_06.csv),
z. B. `irregular/MC1_05_1_HAR_a_F_#_#_01.mat`. Zusätzliche Archiv-Unterordner
dürfen die im Manifest festgehaltenen relativen Pfade nicht ändern.

**Aufbereitung bei mitgelieferten Aufnahme- und LOSO-Manifesten:**

```sh
python -m src.data.ehunam.preprocessing
python -m src.data.ehunam.normalization --loso
```

Erzeugt Amplituden und gültige originale Paketzeiten unter
`data/processed/ehunam/recordings/`, ohne zeitliche Interpolation. Für
Phasenversuche zusätzlich `--include-phase-lrt` bei der Vorverarbeitung angeben
und die in der Konfiguration verlangte Merkmalsdarstellung normalisieren.

**Nur bei fehlenden Indizes lautet die vollständige Reihenfolge:**

```sh
python -m src.data.ehunam.manifest
python -m src.data.ehunam.preprocessing
python -m src.data.ehunam.windowing
python -m src.data.ehunam.loso
python -m src.data.ehunam.normalization --loso
```

Standard: nicht überlappende Fenster von 1 s, LOSO über sieben Personen,
Validierung auf Aufnahmegruppen und Normalisierung ausschließlich aus dem
Training. Andere Fensterlängen benötigen ihre zugehörigen Manifeste.
Details: [Manifeste](../data/manifests/ehunam/README.md),
[Konfigurationen](../configs/ehunam/README.md).

## GJWiFi

**Download:** Die Personenarchive von Mendeley herunterladen und komprimiert
lassen. Der Code erwartet:

```text
data/raw/gjwifi/environment_1/Subject 1.zip
...
data/raw/gjwifi/environment_1/Subject 10.zip
data/raw/gjwifi/environment_2/Subject 11.zip
...
data/raw/gjwifi/environment_3/Subject 30.zip
```

`scripts/download_gjwifi.py` benötigt bereits ein
`data/raw/gjwifi/download_manifest.json` mit URLs, Größen und SHA256. Dieses
Manifest ist nicht im Repository enthalten; die Personenarchive müssen daher
manuell heruntergeladen werden. Die historisch verwendete Mendeley-Version
ist nicht eindeutig dokumentiert; veröffentlicht sind Version 1 und 2. Die
Dateizuordnung und Aufnahmeinformationen sind anhand der mitgelieferten
Indizes zu prüfen. Bytegleichheit zur historischen Datenkopie ist damit nicht
nachgewiesen.

**Aufbereitung:** Zuerst die gemeinsame Ausgangsdarstellung erzeugen:

```sh
python -m src.data.gjwifi.preprocessing
```

Sie liest CSVs direkt aus den ZIPs und erzeugt Signal- und Zeitarrays pro
Person unter `data/processed/gjwifi/log_amplitude/`.
Für den Sechs-Klassen-Vergleich anschließend:

```sh
python -m src.data.gjwifi.paper_preprocessing
python -m src.data.gjwifi.paper_normalization
```

Ergebnis: `data/processed/gjwifi/paper_amplitude_hampel/` mit Hampel-Filter und
sechs Klassen sowie Min-Max-Parameter pro Fold ausschließlich aus dem Training.
Die vorhandenen Fenster- und LOSO-Manifeste unter
`data/manifests/gjwifi/paper_6class/` erhalten.
Falls diese fehlen, zwischen den beiden letzten Befehlen ausführen:

```sh
python -m src.data.gjwifi.windowing --recordings data/manifests/gjwifi/paper_6class/recordings.csv --processed-root data/processed/gjwifi/paper_amplitude_hampel --output data/manifests/gjwifi/paper_6class/windows_1s_overlap10.csv --window-seconds 1 --stride-seconds 0.9
python -m src.data.gjwifi.paper_splitting
```

Das erzeugt Fenster von 1 s mit 10 Prozent Überlappung. Die alternative
Zwölf-Klassen-Pipeline mit Fenstern von 2 s ist in der
[GJWiFi-Anleitung](../configs/gjwifi/README.md) dokumentiert. Ihre Splits und
Normalisierungen dürfen nicht mit der Sechs-Klassen-Variante gemischt werden.

## WISDOM

**Download:**

```sh
python scripts/download_wisdom.py
```

Das Skript verwendet das mitgelieferte Inventar
[`data_assignment.json`](../results/dataset_search/after_wimans/round3/WISDOM/assignment_20261021/data_assignment.json)
mit Google-Drive-IDs. Es lädt 26 HAR-Rohdateien und zwei Beschreibungsdateien
nach `data/raw/wisdom/human_activity_recognition/` und schreibt dort übergeordnet
`data/raw/wisdom/download_manifest.json`. Der historisch dokumentierte Umfang
beträgt etwa 474 MB. Bereits heruntergeladene Dateien werden gegen ein
vorhandenes Downloadmanifest geprüft. Bei Drive-Sperren den Datenlink auf der
Projektseite verwenden und Dateinamen sowie Unterordner des Inventars erhalten.

**Aufbereitung in der TensorFlow-Umgebung:**

```sh
python scripts/run_wisdom_original.py prepare --variant original_50x50
```

Ausgabe: `data/processed/wisdom/original_code_50x50/`, einschließlich Splits,
Originalzeiten und Fensterzuordnung. Die Originalauswahl umfasst 18 Dateien
und Fenster mit 50 Paketen und 50 Merkmalen. Der Split ist ein zufälliger
Fenstersplit und kein Personen-LOSO.

Für die jeweils benötigten Eingabevarianten anschließend:

```sh
python scripts/prepare_wisdom_standardized.py
python scripts/prepare_wisdom_differences.py
```

Die Skripte erzeugen zusätzlich PDF-Auswertungen. Arrays liegen unter
`window_zscore_50x50/` bzw. `amplitude_difference_50x50/`. Standardisierung
erfolgt pro Fenster und Kanal. Differenzen haben den ersten Vektor null und
werden nicht durch Zeit geteilt. Labels, Zeitpunkte und Splitzuordnung werden
übernommen. `paper_100x48` ist eine separate Darstellung und ersetzt die
50-mal-50-Eingaben nicht. Details: [WISDOM-Protokoll](../results/wisdom/README.md).

## NFS-Fi

**Offizielle verarbeitete Daten:**

```sh
python scripts/download_nfsfi_official_demo.py
```

Lädt `Domain1_for_py_dataset.mat` bis `Domain5_for_py_dataset.mat` aus
`Proc_Data0-15.zip` nach `data/raw/nfs_fi/official_processed_demo/`. Die fünf
entpackten Dateien benötigen laut Referenzprotokoll etwa 1,46 GiB; während des
Downloads zusätzlich Platz für komprimierte Teilstücke bereithalten.

Datenrevision auf Hugging Face: `090f7a5f8397960cc70a9cb35cb6f6b0ec35cd7b`.
[`dataset_revision.json`](../results/nfs_fi/official_demo/dataset_revision.json)
und [`zip_entries.json`](../results/nfs_fi/official_demo/zip_entries.json) müssen
für den selektiven Download erhalten bleiben. Das Skript prüft Größe und
CRC32 und schreibt SHA256 in `data_manifest.json`. Die Original-Demo liest
die MATs direkt; keine eigene Normalisierung oder Interpolation vorschalten.

**Zusätzliche Rohzeitdaten für die eigenen Modellvergleiche:**

`scripts/run_nfsfi_validation_comparison.py` benötigt außerdem Zeitarrays aus
`ratio_features/`. Die Demo-MATs allein reichen hierfür nicht. Aus derselben
Datenrevision `Raw_Data0-15.zip` herunterladen und daraus mindestens
`Data_Domain1.mat` bis `Data_Domain5.mat` hier ablegen:

```text
data/raw/nfs_fi/Raw_Data0-15/Data_Domain1.mat
...
data/raw/nfs_fi/Raw_Data0-15/Data_Domain5.mat
```

Mit der Hauptumgebung die fehlenden Shards erzeugen:

```sh
python -m src.data.nfs_fi.preprocessing --domains 1 2 3 4 5 --manifest data/processed/nfs_fi/demo_domains_1_5_samples.csv
```

Der separate Manifestpfad verhindert, dass der vorhandene Gesamtindex durch
einen Fünf-Domänen-Index ersetzt wird. Ausgabe unter
`data/processed/nfs_fi/ratio_features/`, darunter `domain_01_times.npy`,
`domain_01_samples.csv` und entsprechende Dateien für Domänen 2–5. Der
Vergleichscode prüft die Sample-Reihenfolge, Labels und Zeit-Embeddings gegen
die Demo-MATs. Amplituden und Amplitudendifferenzen werden im Runner gebildet;
sie benötigen keinen weiteren Download.

Für andere Versuche über alle 56 Domänen werden zusätzlich `Raw_Data16-35.zip`
und `Raw_Data36-55.zip` samt entsprechenden Unterordnern benötigt. Diese eigene
Pipeline und ihre Gruppen-/Cross-Subject-Splits beschreibt die
[NFS-Fi-Konfiguration](../configs/nfs_fi/README.md). Für den zentralen
Demo-basierten Vergleich die [fünf festen Aufteilungen](../data/manifests/nfs_fi/official_demo_fixed_splits/README.md)
erhalten; eine erneute Original-Demo ist nicht nötig.
Details: [Demo](../results/nfs_fi/official_demo/README.md),
[vollständiger Modellvergleich](../results/nfs_fi/fixed_parameters_complete_table/README.md).

## WiMANS

**Download:** Zuerst sicherstellen, dass
`data/raw/wimans/upstream/dataset/annotation.csv` nach der
[Bezuganleitung](reference_sources.md#wimans) aus der festgelegten WiMANS-Revision
lokal bereitsteht. Dann:

```sh
python scripts/download_wimans_reproduction.py
```

Das Skript wählt Classroom, 5 GHz und 0–5 Personen anhand der Annotation und
lädt 1.881 offizielle NPY-Amplitudenexports nach `data/raw/wimans/amp/`. Es
prüft Form, Datentyp und Paketanzahl und schreibt SHA256 und Größen nach
`results/wimans/reproduction/dataset_manifest.json`.

Die öffentliche Kaggle-Datei-API wird ohne eingebauten Login verwendet. Falls
sie eine Anmeldung verlangt oder kein ZIP zurückgibt, die entsprechenden
Dateien nach Anmeldung über die Kaggle-Seite herunterladen. Erwarteter Pfad:
`data/raw/wimans/amp/<label>.npy`; die Labels stehen in der Annotation.

**Verarbeitung:** Die Original-LSTM-Reproduktion liest die veröffentlichten
Amplituden direkt und übernimmt Padding und Pooling aus dem Originalcode.
Für native Paketfolgen und zeitbewusste Modelle zusätzlich:

```sh
python scripts/prepare_wimans_native.py
```

Das Skript lädt passende Roh-MATs vorübergehend nach `/tmp/wimans-native-raw/`,
prüft ihre Amplituden exakt gegen die NPYs und speichert Zeitstempel unter
`data/processed/wimans/native_times/`. Es korrigiert uint32-Überläufe der
Mikrosekundenzeitstempel. Unter Windows den festgelegten Temporärpfad beachten
bzw. Linux/WSL verwenden. Original-LSTM und native Pipeline unterscheiden
sich in der zeitlichen Verarbeitung. Details:
[Originalreproduktion](../results/wimans/reproduction/README.md),
[native Datenprüfung](../results/wimans/native_lstm_pilot/README.md).

## Ergänzende Untersuchungen und Nachweise

Die Datensatzrecherche unter `results/dataset_search/` ist keine Liste von
Pflichtdownloads. Für archivierte Versuche gelten die jeweiligen Protokolle:
[DeepSeg](../results/deepseg/README.md),
[SiMWiSense](../results/simwisense/README.md),
[CommCSI-HAR](../results/commcsi_har/phase1/README.md) und
[NTU-Fi](../results/ntu_fi/audit/README.md). Die Rohdaten der archivierten
DeepSeg- und SiMWiSense-Versuche sind nicht Bestandteil des Repositorys.

Bei neuen Downloads ein eigenes Protokoll mit Quelle, Version, Dateiliste
und SHA256 aufbewahren. Historische Nachweise nicht durch neue Prüfergebnisse
ersetzen. Erreichbare Quellen und erzeugte Arrays allein garantieren keine
identischen trainierten Modellgewichte.
