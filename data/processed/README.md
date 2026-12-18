# Verarbeitete Daten

Dieser Ordner enthält reproduzierbar erzeugte Trainingsdaten. Die großen
WiFi-Datenarrays werden nicht mit Git versioniert; die 25 kleinen synthetischen
Toy-Archive unter `toy/` bleiben versioniert. Die Vorverarbeitung und
die Manifeste unter `data/manifests/` dokumentieren ihre Erzeugung und Zuordnung.

Struktur:

```text
data/processed/toy/
data/processed/ehunam/
data/processed/gjwifi/
data/processed/wisdom/
data/processed/nfs_fi/
data/processed/wimans/
```

Der Toy-Generator und die Toy-Experimente verwenden ausschließlich
`data/processed/toy/`. Die EHUNAM-Pipeline schreibt entsprechend nach
`data/processed/ehunam/`.

Die vorhandenen Toy-Archive wurden unverändert aus `data/generated/` hierher
verschoben. Der alte Ordnername bleibt als relative symbolische Verknüpfung
auf `data/processed/toy/` erhalten. Generatoren, Konfigurationen und
Visualisierungen verwenden den einheitlichen neuen Speicherort. Das Verschieben
erzeugt keine neuen Zufallsdaten und ändert weder Samples noch Splits.

## Gemeinsame GJWiFi-Zeitdateien

Die Amplitudenvarianten `gjwifi/log_amplitude/` und
`gjwifi/paper_amplitude_hampel/` haben für 29 Personen byteidentische
Zeitdateien. Diese liegen einmalig in `gjwifi/shared_timestamps/`.
Relative symbolische Links erhalten die bisherigen Dateipfade in beiden
Varianten. Amplitudenarrays und Aufnahme-Manifeste bleiben getrennt.

Die beiden Zeitdateien von Person 3 haben unterschiedliche Arraylängen und
bleiben an ihren ursprünglichen Speicherorten. Es wurden weder Zeitwerte
gekürzt noch fehlende Werte ergänzt.

Prüfsummen und die zugehörigen Dateipfade stehen in
[`shared_timestamps_provenance.json`](../manifests/gjwifi/shared_timestamps_provenance.json).
Gemeinsame Dateien als feste Eingaben behandeln. Beide GJWiFi-Vorverarbeitungen
schreiben bei `--overwrite` zunächst temporäre Dateien und ersetzen dann den
jeweiligen Ausgabepfad; eine Neuberechnung ersetzt somit den Link der betreffenden
Variante durch eine eigene Datei.

## Gemeinsame WISDOM-Zuordnungen

Die Varianten `wisdom/original_code_50x50/`, `wisdom/window_zscore_50x50/`
und `wisdom/amplitude_difference_50x50/` verwenden dieselben Fenster, Labels
und Paketzeitstempel. Ihre sechs identischen `*_y.npy`- und
`*_provenance.npz`-Dateien liegen gemeinsam in
`wisdom/shared_50x50_metadata/`; die bisherigen Pfade bleiben als relative
symbolische Links erhalten. Die `*_x.npy`-Dateien mit Originalamplituden,
standardisierten Amplituden und Differenzen bleiben getrennt.

Die ursprünglichen Manifeste und ihre Prüfsummen bleiben gültig. Die gemeinsame
Ablage ist in
[`shared_50x50_metadata_provenance.json`](../manifests/wisdom/shared_50x50_metadata_provenance.json)
dokumentiert. Eine erneute Vorbereitung ersetzt den jeweiligen Link durch
eine neue Datei. Die `100 × 48`-Variante ist von dieser Zusammenlegung ausgenommen.
