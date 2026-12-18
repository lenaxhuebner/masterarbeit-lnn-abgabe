# Originalquellen und Lizenzen

Die Herkunft der Referenzprojekte ist in [UPSTREAM.json](UPSTREAM.json) mit
Revisionen und Dateiprüfsummen festgehalten. Die Lizenzangaben beziehen sich
jeweils auf die verwendete Originalrevision.

| Projekt | Verwendete Revision | Bereitstellung |
|---|---|---|
| NFS-Fi | [`17b0b8dd4109e13efe2efd9fc2f35c3f0c01881c`](https://github.com/DeepWiSe888/NFS-Fi/tree/17b0b8dd4109e13efe2efd9fc2f35c3f0c01881c) | Ausgewählte Originaldateien mit der unveränderten [GPL-3.0-Lizenzdatei](nfs_fi/LICENSE) |
| SiMWiSense | [`b15c2548c22c7bbdf8fc78c60397c4d75aa9a237`](https://github.com/kfoysalhaque/SiMWiSense/tree/b15c2548c22c7bbdf8fc78c60397c4d75aa9a237) | Ausgewählte Originaldateien mit der unveränderten [GPL-3.0-Lizenzdatei](simwisense/LICENSE) |
| WISDOM | [`577ca900e4048d7a0b914d763049841d546d9484`](https://github.com/senselab-iitm/wisdom/tree/577ca900e4048d7a0b914d763049841d546d9484) | [Externe Originalquelle](wisdom/SOURCE.md); separat beziehen |
| WiMANS | [`c36f94f20a5834fed22c6c208bb893ae4ae3f4e4`](https://github.com/huangshk/WiMANS/tree/c36f94f20a5834fed22c6c208bb893ae4ae3f4e4) | [Externe Originalquelle](wimans/SOURCE.md); separat beziehen |

Für WISDOM und WiMANS wurde in den festgehaltenen Revisionen keine
Weiterverbreitungslizenz identifiziert. Ihre Originalprogramme, README-Dateien,
Umgebungsdateien und übernommenen Begleitdateien werden daher nicht mitgeliefert.
Das gilt auch für die früher gespeicherten WISDOM-Codekopien aus anderen
Revisionen in den Rechercheunterlagen. Eigene Versuchsprotokolle und
Herkunftsnachweise bleiben erhalten.

## Einrichtung und bisherige Pfade

Die [Anleitung zu externem Referenzcode](../docs/reference_sources.md) beschreibt
den Bezug der festgelegten Revisionen und die Herstellung der benötigten
lokalen Pfade. Die eigenen Startskripte verwenden diese Dateien erst nach
dieser Einrichtung. Ein separat bezogener Datenbestand hat eigene Bedingungen;
die Quellcodelizenzen treffen keine Aussage über Datensatzrechte.

NFS-Fi bleibt über `results/nfs_fi/official_demo/source/` erreichbar.
Die SiMWiSense-Verknüpfungen unter
`results/dataset_search/after_wimans/round3/SiMWiSense/` zeigen auf die
mitgelieferten Originaldateien. Deren Quellenhinweise und Lizenztext bleiben
erhalten. Die Lizenzdatei liegt jeweils auf der obersten Projektebene unter
`third_party/` und gilt für die zugehörigen Originaldateien und deren lokale
Verknüpfungen.
