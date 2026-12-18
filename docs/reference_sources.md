# Externen Referenzcode einrichten

WISDOM und WiMANS werden aus den Originalrepositories in den unten genannten
Revisionen bezogen. Die öffentliche Abgabefassung enthält Verweise und
Prüfsummen, aber keine Kopien dieser Quellen. Vor einer eigenen Nutzung und
Weitergabe sind die Bedingungen des jeweiligen Originalprojekts zu klären.

Die folgenden Befehle setzen Git und Python voraus und werden aus der
Projektwurzel ausgeführt. Sie laden die Originaldateien in lokale, durch
`.gitignore` ausgeschlossene Ordner. Bereits vorhandene lokale Checkouts
müssen vorab gesichert und separat behandelt werden; die Beispiele beschreiben
die erste Einrichtung aus einer frischen Abgabekopie.

## WISDOM

Original: [senselab-iitm/wisdom](https://github.com/senselab-iitm/wisdom),
Revision `577ca900e4048d7a0b914d763049841d546d9484`.

```sh
git clone --no-checkout https://github.com/senselab-iitm/wisdom.git external_sources/wisdom
git -C external_sources/wisdom -c core.autocrlf=false checkout --detach 577ca900e4048d7a0b914d763049841d546d9484
git -C external_sources/wisdom rev-parse HEAD
python -c "import shutil; shutil.copytree('external_sources/wisdom', 'third_party/wisdom', dirs_exist_ok=True, ignore=shutil.ignore_patterns('.git'))"
```

Die letzte Ausgabe muss der genannten Revision entsprechen. Für die bisherigen
Loaderpfade werden anschließend lokale Kopien der Skripte und des bereits
mitgelieferten Revisionsnachweises angelegt:

```sh
python -c "from pathlib import Path; import shutil; p=Path('results/dataset_search/after_wimans/round3/WISDOM'); p.mkdir(parents=True, exist_ok=True); shutil.copytree('third_party/wisdom/scripts', p/'scripts', dirs_exist_ok=True); shutil.copyfile('third_party/wisdom/commit.txt', p/'commit.txt')"
```

Damit stehen `scripts/train_models/train_rnn_models.py` und
`scripts/data_related/preprocess.py` am vom WISDOM-Adapter erwarteten Ort zur
Verfügung. Die Verarbeitungsschritte folgen der [Datenanleitung](datasets.md).

## WiMANS

Original: [huangshk/WiMANS](https://github.com/huangshk/WiMANS),
Revision `c36f94f20a5834fed22c6c208bb893ae4ae3f4e4`.

```sh
git clone --no-checkout https://github.com/huangshk/WiMANS.git external_sources/wimans
git -C external_sources/wimans -c core.autocrlf=false checkout --detach c36f94f20a5834fed22c6c208bb893ae4ae3f4e4
git -C external_sources/wimans rev-parse HEAD
python -c "import shutil; shutil.copytree('external_sources/wimans', 'third_party/wimans', dirs_exist_ok=True, ignore=shutil.ignore_patterns('.git'))"
python -c "import shutil; shutil.copytree('third_party/wimans', 'data/raw/wimans/upstream', dirs_exist_ok=True, ignore=shutil.ignore_patterns('.git', 'SOURCE.md'))"
```

Die lokalen Originaldateien enthalten unter anderem `dataset/annotation.csv`,
`environment.yaml` und `benchmark/wifi_csi/`. Sie werden für Downloadauswahl,
Klassenbelegung und Referenzversuche benötigt. Erst danach folgen die
[Einrichtung der Python-Umgebung](environments.md) und die
[Datenbeschaffung](datasets.md#wimans).

## Mitgelieferter Referenzcode

Für NFS-Fi und SiMWiSense sind ausgewählte Originaldateien einschließlich der
jeweiligen Original-Lizenzdatei enthalten. Revisionen und Lizenzquellen stehen
in der [Übersicht](../third_party/README.md). Änderungen an eigenen Adaptern
und historischen Kompatibilitätsfassungen sind in den Versuchsprotokollen
dokumentiert; Originaldateien und eigene Implementierungen sind getrennt
gekennzeichnet.
