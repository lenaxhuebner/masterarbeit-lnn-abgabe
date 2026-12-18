# Python-Umgebungen einrichten

Alle Befehle werden aus der Projektwurzel ausgeführt. Die Paketlisten
dokumentieren verwendete Versionen. Betriebssystem, Python-Version und
NVIDIA-Treiber müssen zur jeweiligen Umgebung passen. Die Prüfungen vom
11. Dezember 2026 sind unten von den historischen Versionsnachweisen getrennt.

## Hauptumgebung

Die Einrichtung steht in der [Projekt-README](../README.md#python-umgebungen).
`requirements.txt` gehört zur Hauptumgebung; diese wird unter anderem für
PyTorch-Modelle und die Erzeugung der WISDOM-Referenzgewichte verwendet.
Die separaten TensorFlow-Adapter werden in der folgenden Umgebung ausgeführt.

Die unveränderte `requirements.txt` wurde mit Python 3.14.4 unter Linux x86_64
in einer frischen Umgebung installiert. `pip check`, die Projekttests,
17 `--help`-Einstiegspunkte, das Laden eines vorhandenen Toy-Datensatzes und
ein PDF-Export waren erfolgreich. Testwerkzeug: `pytest==9.2.0`.
Neue GPU-Trainings wurden dafür nicht ausgeführt.

Für `python -m venv` muss auch `ensurepip` verfügbar sein. Auf Debian/Ubuntu
liefert das passende Paket, beispielsweise `python3.14-venv`, diese Funktion.
Nach Installation dieser Voraussetzung können die Befehle aus der
Projekt-README verwendet werden.

## Windows und symbolische Links

Die historischen Trainingsqueues verwenden teilweise Bash, `fcntl` und
Linux-Pfade. Für diese Abläufe ist Linux beziehungsweise WSL erforderlich.
Die Kernmodelle und ein Großteil der Projekttests lassen sich auch mit einem
Windows-Interpreter ausführen.

Ein Git-Checkout muss die symbolischen Links erhalten. Unter Windows setzt
deren Erstellung passende Berechtigungen voraus; ohne diese legt Git je nach
Konfiguration Textplatzhalter an. Betroffen sind unter anderem die historischen
Referenzcodepfade, `data/generated/` und verknüpfte Splitdateien. Die
[Zuordnung der Verknüpfungen](datasets.md#originalcode-und-verknüpfungen)
beschreibt die Ziele. Tests für symbolische Links benötigen ebenfalls diese
Berechtigungen. Ein Archiv, das Links durch vollständige Dateikopien ersetzt,
kann ohne Linkunterstützung gelesen werden; die Tests der Linkstruktur gelten
dann nur für den ursprünglichen Git-Checkout.

## TensorFlow für DeepSeg und WISDOM

Die historischen Läufe verwendeten Python 3.11.17, TensorFlow 2.15.1 und
Keras 2.15.0. Der Pfad `results/deepseg/setup/venv/` wurde anschließend auch
von WISDOM-Skripten verwendet. Er ist in mehreren Startskripten festgelegt.

Für eine neue Umgebung muss zunächst ein passender Python-3.11-Interpreter
installiert sein. Beispiel mit dem Befehl `python3.11`:

```sh
python3.11 -m venv results/deepseg/setup/venv
results/deepseg/setup/venv/bin/python -m pip install --index-url https://pypi.org/simple -r results/wisdom/runs/har_rnn_70_35_original_seed1/environment.txt
```

Diese WISDOM-Liste enthält zusätzliche Pakete für Datenaufbereitung und
Grafiken. Die frühere DeepSeg-Liste liegt separat in
[`requirements.lock.txt`](../results/deepseg/setup/requirements.lock.txt).
Die WISDOM-Liste wurde unverändert in einer frischen Umgebung mit Python
3.11.17 installiert. `pip check`, der Import von `tf-slim` und der Vorwärtslauf
des originalen LSTM mit 49.036 trainierbaren Parametern sind erfolgreich.
CfC, CfC-AutoNCP und LTC bestehen die vorhandenen Prüfungen gegen die gespeicherten
PyTorch-Referenzen innerhalb der dort festgelegten Toleranzen. Diese Prüfungen
liefen auf der CPU und ersetzen keinen neuen vollständigen Trainingslauf.
Für spätere WISDOM-Varianten sind die jeweiligen `environment.txt` und
`environment.json` im Laufverzeichnis maßgeblich; die erste Liste ist kein
Nachweis einer identischen Umgebung für sämtliche späteren Läufe.

Die Listen enthalten NVIDIA-CUDA-Pakete für Linux. Der NVIDIA-Treiber wird
dadurch nicht installiert. Die Startskripte setzen die Bibliothekspfade
innerhalb der Umgebung. Nach der Einrichtung lässt sich TensorFlow ohne
Training prüfen:

```sh
results/deepseg/setup/venv/bin/python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
```

Ein erfolgreicher Import bestätigt noch keine vollständige Reproduktion.
DeepSeg verwendet `compat.v1` und `tf-slim` anstelle des ursprünglichen
TensorFlow-1.8-Binaries. Die Rohdaten des archivierten DeepSeg-Versuchs sind
nicht Bestandteil des Repositorys und müssen separat beschafft werden.

Python-Interpreter und virtuelle Umgebungen werden auf dem Zielrechner
eingerichtet. Versionen, Installationslogs, angepasster Modellcode und
Versuchsprotokolle sind im Repository dokumentiert.

## Weitere Referenzprojekte

- **WiMANS:** Die Autorenumgebung steht in der Originalrevision unter
  [`environment.yaml`](https://github.com/huangshk/WiMANS/blob/c36f94f20a5834fed22c6c208bb893ae4ae3f4e4/environment.yaml).
  Der Originalcode wird nach der [Bezuganleitung](reference_sources.md) separat eingerichtet.
  Sie enthält unter anderem `ptflops`; dieses Paket fehlt in der aktuellen
  Hauptumgebung. Die YAML-Datei enthält einen ursprünglichen absoluten
  Conda-Präfix; lokale Installationspfade sind beim Einrichten anzupassen. Hinweise zum eigenen
  Lauf stehen im [Reproduktionsprotokoll](../results/wimans/reproduction/README.md).
  Die dort gespeicherten Kernversionen wurden mit Python 3.9.12 in einer
  frischen Umgebung installiert und für den CSI-Wrapper geprüft:

  ```sh
  python3.9 -m venv data/processed/wimans/env
  data/processed/wimans/env/bin/python -m pip install --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu117 torch==2.0.1+cu117 torchvision==0.15.2+cu117 numpy==1.21.5 pandas==1.4.2 scipy==1.7.3 scikit-learn==1.0.2 ptflops==0.7
  data/processed/wimans/env/bin/python -m pip install --index-url https://pypi.org/simple ncps==1.0.1 future==1.0.0
  data/processed/wimans/env/bin/python -m pip check
  ```

  `pip check`, der Import des unveränderten Originalcodes und CPU-Vorwärtsläufe
  des Original-LSTM, der CfC-Variante und des Native-LSTM waren erfolgreich.
  Die Kernversionen entsprechen dem Reproduktionsprotokoll; transitive Pakete
  und Builds ersetzen nicht die vollständige historische Conda-Umgebung.
  Diese Prüfung umfasst keinen neuen WiMANS-Trainingslauf. Auf einem neuen
  Rechner muss Python 3.9 zunächst verfügbar sein.
- **NFS-Fi:** Die originale
  [`requirements.txt`](../third_party/nfs_fi/requirements.txt) enthält lokale
  `file://`-Buildpfade des Autorenrechners. Sie kann daher nicht unverändert
  als portable Pip-Installationsliste verwendet werden. Die verwendete
  Demo-Umgebung ist im [Referenzversuch](../results/nfs_fi/official_demo/README.md)
  dokumentiert.
  Die eigenen NFS-Fi-Adapter und Tests funktionieren in der geprüften
  Hauptumgebung. `scripts/run_nfsfi_official_demo.py` hat keinen
  `--help`-Modus: sein direkter Aufruf ist ein Trainingsstart und gehört
  nicht zur Prüfung der Hilfe-Einstiegspunkte.

Die Originaldateien werden nicht durch neu geschätzte Paketversionen ersetzt.
