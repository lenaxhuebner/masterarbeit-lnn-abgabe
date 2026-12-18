# Ergebnis: Zeitinformation unter Paketverlust

Alle900 Fälle erfolgreich ausgewertet und auf eindeutige Abdeckung geprüft:
zwölf vorhandene CfC-Checkpoints, drei Inferenz-Zeitbedingungen,25 Fälle
je Kombination. Ausschließlich Validierung; keine erneuten Trainingsläufe.

Am CfC mit echten Sekundenabständen trainiert, identische Gewichte:

| Verlust | Echte Δt | Konstante Δt |
|---|---:|---:|
| Ohne zusätzliche Verluste | 94,51 % | 94,41 % |
| 70 % zufällig | 86,24 % | 86,15 % |
| 70 % zusammenhängend | 85,84 % | 85,96 % |

Mittel über drei Trainings-Seeds, bei Verlusten zunächst Mittel über drei
identische Maskenwiederholungen je Seed. Der Austausch der Zeitangabe
verändert die mittlere Accuracy bei70 % Verlusten nur um+0,10 bzw.-0,11
Prozentpunkte. Auch nominale, anhand der bekannten simulierten Paketindizes
kompensierte Lücken erreichen nahezu dieselben Werte86,24 % /85,86 %.
Damit ist echte Zeitinformation für die gute Verlustrobustheit dieser
Sekunden-Konfiguration bisher kein klar erkennbarer Hauptfaktor.

Unterschiedlich trainierte Modelle: konstante Sekunden erreichen bei70 %
Verlusten85,68 % /85,19 %, echte Sekunden86,24 % /85,84 %. Diese kleinen
Unterschiede sind vom Austausch bei identischen Gewichten zu unterscheiden.
Konstant1 trainierte Modelle erreichen86,41 % /86,52 %. Normierte echte
Abstände bringen keinen konsistenten Gewinn:82,98 % /85,71 %. Die normierten
Modelle reagieren stärker auf den Austausch der Zeiteingabe, ohne dadurch
im nativen Vergleich robuster zu sein.

Kein allgemeiner Beweis, dass Zeitinformation für CfC nutzlos ist. Drei
Trainings-Seeds, bekannte Validierungsfenster und erhaltene Randpakete;
Inferenz-Austausch kann Verteilungsverschiebung erzeugen. Schlussfolgerung
auf diese Modelle und Verlustbedingungen begrenzt.

[Vollständige Tabellen](RESULTS.md) · [Coverage-Prüfung](coverage_verification.json).
