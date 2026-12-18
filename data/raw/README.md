# Rohdaten

Dieser Ordner ist für die externen Datensatzdateien einschließlich der
veröffentlichten vorverarbeiteten Exporte vorgesehen. Die Daten werden separat
heruntergeladen. Quellen, verwendete Teilmengen und Verarbeitungsschritte
stehen in der [Datenanleitung](../../docs/datasets.md).

| Unterordner | Erwartete Daten und Hinweise |
|---|---|
| `ehunam/` | CSI-MAT-Aufnahmen, nach regulärem und unregelmäßigem Aufnahmeverfahren geordnet; [Manifeste](../manifests/ehunam/README.md) |
| `gjwifi/` | Komprimierte Archive `environment_1` bis `environment_3`; Downloadprüfsummen in `gjwifi/download_manifest.json`; [Vorverarbeitung](../../configs/gjwifi/README.md) |
| `wisdom/` | HAR-Rohaufnahmen unter `human_activity_recognition/`; Downloadprüfsummen in `wisdom/download_manifest.json`; [Daten- und Downloadanleitung](../../results/wisdom/README.md) |
| `nfs_fi/` | Fünf offizielle, bereits vorverarbeitete Demo-MAT-Dateien unter `official_processed_demo/`; [Referenzversuch und Beschaffung](../../results/nfs_fi/official_demo/README.md) |
| `wimans/` | Amplitudenexports unter `amp/` und begrenzte Rohdatenproben unter `raw_probes/`; [Manifest und Beschaffung](../../results/wimans/reproduction/README.md) |

`wimans/upstream/` ist eine Verknüpfung auf den Originalcode unter
`third_party/wimans/`; dieser Code bleibt versioniert. Er ist kein Rohdatenexport.
Die Rohdaten der archivierten [DeepSeg](../../results/deepseg/README.md)- und
[SiMWiSense](../../results/simwisense/README.md)-Versuche sind nicht Bestandteil
des Repositorys. Die zugehörigen Protokolle dokumentieren die Untersuchungen.

Lokale Struktur:

```text
data/raw/ehunam/
├── regular/       MC1_01A und MC1_02A (äquidistante 20-MHz-Aufnahmen)
└── irregular/     übrige MC1-Sets (normaler, unregelmäßiger CSI-Empfang)
```

Vorverarbeitungsskripte dürfen Dateien in diesem Ordner nur lesen.

Die Einteilung bezeichnet das zeitliche Aufnahmeverfahren. Sie verändert die
MAT-Dateien nicht. Die tatsächlichen `TimeStamp`-Werte werden bei der späteren
Datenvalidierung zusätzlich geprüft.
