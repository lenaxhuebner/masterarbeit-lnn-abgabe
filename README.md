# Liquid Neural Networks für Human Activity Recognition

Code zu den Untersuchungen mit synthetischen Zeitreihen und WiFi-CSI-Daten.
Das Repository enthält die Implementierungen, Konfigurationen, Modellgewichte,
Versuchsprotokolle und Auswertungen der Masterarbeit.

## Ordnerstruktur

| Ordner | Inhalt |
|---|---|
| `src/data/` | Datengeneratoren, Loader, Vorverarbeitung und Split-Erzeugung |
| `src/models/` | Rekurrente Modelle und Encoder |
| `src/training/` | Gemeinsame Trainings- und Auswertungsfunktionen |
| `src/experiments/` | Experimentadapter und gemeinsame Versuchssteuerung |
| `src/analysis/`, `src/visualization/` | Auswertung und PDF-Erzeugung |
| `scripts/` | Ergänzende Versuche, Reproduktionen, Queues und Plot-Einstiegspunkte |
| `third_party/` | Lizenzierter Referenzcode sowie Quellenverweise, Revisionen und Prüfsummen externer Originale |
| `configs/` | Modell- und Trainingsparameter |
| `tests/` | Eigene Projekttests |
| `data/` | Synthetische Daten, Split-Manifeste und Ablagepfade für externe Roh- und Verarbeitungsdaten |
| `results/` | Gespeicherte Resultate, Protokolle und benötigter Referenzcode |
| `figures/` | Wissenschaftliche Abbildungen als PDF und zugehörige Metadaten |
| `docs/` | Ausführliche Bedienhinweise |

Alle Befehle sind vom Projektverzeichnis aus auszuführen. Ergänzende
Anleitungen stehen bei den jeweiligen Datensätzen und Skripten.

## Python-Umgebungen

`requirements.txt` enthält die festgehaltenen Paketversionen der aktuellen
Hauptumgebung. Die Liste wurde unverändert in UTF-8 gespeichert. Die
Installation wurde unter Linux x86_64 mit Python 3.14.4 in einer frischen
Umgebung geprüft. Das zur Python-Version passende `venv`-Modul muss installiert
sein; unter Debian/Ubuntu ist das beispielsweise `python3.14-venv`.

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install --index-url https://pypi.org/simple -r requirements.txt
```

Historische Referenzversuche verwenden teilweise andere Umgebungen:
insbesondere WISDOM mit TensorFlow/Keras sowie NFS-Fi und WiMANS mit den
Versionen des jeweiligen Originalcodes. Die Haupt-Paketliste ersetzt diese
Umgebungen nicht. Versionsnachweise und Startanleitungen finden sich in den
jeweiligen Ergebnisordnern, etwa
[WISDOM](results/wisdom/README.md),
[NFS-Fi-Referenz](results/nfs_fi/official_demo/README.md) und
[WiMANS-Referenz](results/wimans/reproduction/README.md).
Die [Hinweise zur Einrichtung](docs/environments.md) erläutern die getrennten
Umgebungen und die Grenzen der gespeicherten Paketlisten.

## Daten und Einstiegspunkte

Die [Datenanleitung](docs/datasets.md) beschreibt die Downloadquellen,
verwendeten Teilmengen, Ablagepfade und Verarbeitungsschritte der Datensätze.
Für das Training mit realen WiFi-CSI-Daten müssen die jeweiligen Rohdaten
separat heruntergeladen und aufbereitet werden. Die zugehörigen Konfigurationen
und Split-Manifeste sind im Repository enthalten.

Die 25 kleinen synthetischen Toy-Archive liegen versioniert unter
`data/processed/toy/`. `data/generated/` ist eine relative Verknüpfung auf
diesen Ordner und erhält historische Pfade.

- **Toy:** [Erzeugung und Experimente](docs/toy_usage.md),
  [Konfigurationen](configs/toy/README.md).
- **EHUNAM:** [Manifeste und LOSO-Aufteilung](data/manifests/ehunam/README.md),
  [Experimentadapter](src/experiments/ehunam/README.md),
  [Konfigurationen](configs/ehunam/README.md).
- **GJWiFi:** [Konfigurationen und Versuche](configs/gjwifi/README.md);
  Einstieg über `python -m src.experiments.gjwifi.run --help`.
- **WISDOM:** [Referenzcode, Daten und ursprüngliche Vergleiche](results/wisdom/README.md);
  weitere Varianten über die `scripts/run_wisdom_*.py`-Skripte.
- **NFS-Fi:** [Datenaufbereitung](data/manifests/nfs_fi/README.md),
  [Konfigurationen](configs/nfs_fi/README.md),
  [Original-Demo](results/nfs_fi/official_demo/README.md).
- **WiMANS:** [Originalreproduktion](results/wimans/reproduction/README.md)
  und [Einpersonenversuch](results/wimans/single_person_lstm/README.md).

Ausgewählte Originaldateien von NFS-Fi und SiMWiSense liegen mit den
Original-Lizenzdateien unter [`third_party/`](third_party/README.md). WISDOM
und WiMANS werden separat aus den angegebenen Originalrevisionen bezogen;
[Einrichtung und Ablagepfade](docs/reference_sources.md) sind dokumentiert.
Quellen, Revisionen und historische Prüfsummen bleiben nachvollziehbar.

## Ergebnisse und ihre Quellen

| Datensatz | Ergebnisse, Protokolle und Reproduktion |
|---|---|
| Synthetische Daten | [Datenvarianten und Experimentaufrufe](docs/toy_usage.md), [Macro-F1-Modellvergleich](figures/toy/results/final/model_comparisons/overview/model_comparison_f1_macro.pdf) und [Abbildungserzeugung](figures/toy/README_thesis_style.md). |
| EHUNAM | [LOSO-Splits](data/manifests/ehunam/README.md), [Modellvergleich als PDF](figures/ehunam/loso_model_comparison/ehunam_loso_model_comparison.pdf), [Werte](figures/ehunam/loso_model_comparison/ehunam_loso_model_comparison_values.csv) und [Provenienz mit den ausgelassenen LTC-Läufen](figures/ehunam/loso_model_comparison/ehunam_loso_model_comparison_provenance.json). [Auswertungsskript](scripts/plot_ehunam_loso_model_comparison.py). |
| GJWiFi | [Vorverarbeitung und Konfigurationen](configs/gjwifi/README.md), [Zeitkontrollen](results/gjwifi/time_controls/e1_t04_seed1/README.md) und [Paketverlustauswertung](figures/gjwifi/packet_loss/e1_t04_seed1/README.md). |
| NFS-Fi | [Original-Demo](results/nfs_fi/official_demo/README.md), [festgelegte Splits](data/manifests/nfs_fi/official_demo_fixed_splits/README.md), [vollständiger Vergleich mit 150 Läufen](results/nfs_fi/fixed_parameters_complete_table/README.md), [Ergebnistabelle als CSV](results/nfs_fi/fixed_parameters_complete_table/table.csv) und [Modellvergleich als PDF](figures/nfs_fi/nfsfi_model_comparison.pdf). [Auswertungsskript](scripts/plot_nfsfi_model_comparison.py). |
| WISDOM | [Referenzversuch und Varianten](results/wisdom/README.md), [Modell-, Eingabe- und Zeitvergleiche](figures/wisdom/experiment_summary/README.md) sowie [Paketverlustprotokoll](results/wisdom/time_packet_loss/README.md). |
| WiMANS | [Originalreproduktion](results/wimans/reproduction/README.md), [Einpersonenversuch](results/wimans/single_person_lstm/README.md) und [Paketverlustprotokoll](results/wimans/packet_loss/README.md). |
| Ergänzende Untersuchungen | [Datensatzrecherche](results/dataset_search/after_wimans/README.md), [DeepSeg](results/deepseg/README.md), [SiMWiSense](results/simwisense/README.md), [CommCSI-HAR](results/commcsi_har/phase1/README.md) und [NTU-Fi](results/ntu_fi/audit/README.md). |

Für die wissenschaftliche Einordnung sind Split, Checkpointwahl und
Aggregation des jeweiligen Versuchs maßgeblich. EHUNAM nutzt LOSO auf Personen
und bestimmt den Checkpoint über den Validierungsverlust. NFS-Fi passt je ein
Modell an die Zielperson an und gewichtet die Zielpersonen nach Mittelung über
Seeds gleich. Die WISDOM-Übersicht zeigt Validierungsergebnisse auf einem
bekannten Fenstersplit. Die WiMANS-Originalreproduktion wählt entsprechend dem
Originalverfahren den Checkpoint anhand der Test-Accuracy.

## Tests

```sh
.venv/bin/python -m pip install --index-url https://pypi.org/simple pytest==9.2.0
.venv/bin/python -m pytest -q
```

`pytest.ini` begrenzt die automatische Suche auf `tests/`. Fremde Tests aus
heruntergeladenen Referenzprojekten werden dabei nicht ausgeführt.
Die frische Hauptumgebung wurde mit den Projekttests geprüft. Zusätzlich wurden 17
Kommandozeilen-Einstiegspunkte mit `--help`, der Toy-Loader und ein PDF-Export
geprüft. Diese Prüfungen starten keine vollständigen Trainingsläufe.

## Abbildungen

Grafiken werden ausschließlich als PDF erzeugt. Hinweise zu Formatierung
und Reproduktion stehen unter anderem in
[Toy-Abbildungen](figures/toy/README_thesis_style.md) und in den jeweiligen
Grafikordnern.
