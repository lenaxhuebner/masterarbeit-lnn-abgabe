# Modellvergleich auf dem regulaeren 3-Sekunden-Datensatz

Alle Modelle wurden mit den Parametern aus den jeweiligen
`configs/toy/final/final_*_settings.json`-Dateien trainiert. Der Datensatz umfasst 600
Samples mit jeweils 45 gleichmaessig verteilten Messpunkten ueber 3 Sekunden.
Fuer jedes Modell wurden die Seeds 1, 2 und 3 sowie 20 Epochen verwendet.

| Modell | Hidden Size | Layer | Test-Accuracy | Macro-F1 | Test-Loss |
|---|---:|---:|---:|---:|---:|
| CfC | 32 | 2 | 0.996 +/- 0.006 | 0.996 +/- 0.006 | 0.742 +/- 0.544 |
| CfC AutoNCP | 64 | 1 | 0.996 +/- 0.006 | 0.996 +/- 0.006 | 1.003 +/- 0.189 |
| GRU | 32 | 2 | 0.993 +/- 0.013 | 0.992 +/- 0.014 | 0.522 +/- 0.262 |
| LTC-Prototyp | 32 | 2 | 0.996 +/- 0.006 | 0.997 +/- 0.006 | 0.407 +/- 0.270 |

Die Klassifikationsleistungen liegen sehr nah beieinander. CfC, AutoNCP-CfC
und der LTC-Prototyp erreichen denselben mittleren Accuracy-Wert. Die GRU liegt
geringfuegig darunter und zeigt ueber die drei Seeds eine etwas groessere
Streuung. Aufgrund der insgesamt sehr hohen Werte bietet der regulaere
Toy-Datensatz nur eine geringe Trennschaerfe zwischen den Modellarchitekturen.
