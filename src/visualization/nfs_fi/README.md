# NFS-Fi-Visualisierung

Ein einzelnes Rohdaten-Sample wird mit CSI-Amplituden-Heatmap, ausgewählten
CSI-Zeitreihen, RSSI und den echten unregelmäßigen Paketabständen dargestellt:

```bash
PYTHONPATH=. .venv/bin/python -m src.visualization.nfs_fi \
  --domain 37 --sample-index 0
```

Die Ausgabe wird standardmäßig unter `figures/nfs_fi/` gespeichert.
