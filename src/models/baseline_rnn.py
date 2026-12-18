import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class GRUClassifier(nn.Module):
    """Simple recurrent baseline for the toy HAR dataset."""

    def __init__(
        self,
        input_size: int = 6,
        hidden_size: int = 64,
        num_classes: int = 6,
        num_layers: int = 1,
        dropout: float = 0.0,
        activation: str = "gru_internal",
    ) -> None:
        super().__init__()
        self.activation = activation

        # Klassische GRU-Baseline: verarbeitet die Sequenz in ihrer Reihenfolge,
        # nutzt aber keine expliziten Zeitabstaende zwischen Messpunkten.
        # nn.GRU verwendet intern feste Gate-Aktivierungen; activation wird
        # deshalb nur zur einheitlichen Experiment-API akzeptiert.
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Der finale Hidden State wird auf die Aktivitaetsklassen abgebildet.
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(
        self,
        signals: torch.Tensor,
        delta_times: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # delta_times wird absichtlich ignoriert. Dadurch dient die GRU als
        # Vergleich zu CfC/LNN-Modellen, die unregelmaessige Zeitabstaende nutzen.
        del delta_times

        # Gepackte Sequenzen verhindern, dass aufgefuellte Werte variabel langer
        # Signale als echte GRU-Eingaben verarbeitet werden.
        gru_input = signals
        if lengths is not None:
            # pack_padded_sequence uebergibt PyTorch nur die ersten lengths[i]
            # Werte jedes Signals. enforce_sorted=False erlaubt die zufaellige
            # Reihenfolge der Signale im Trainingsbatch.
            gru_input = pack_padded_sequence(
                signals,
                lengths.detach().cpu(),
                batch_first=True,
                enforce_sorted=False,
            )

        # hidden enthaelt den letzten echten Zustand jeder GRU-Schicht.
        _, hidden = self.gru(gru_input)
        last_hidden = hidden[-1]
        return self.classifier(last_hidden)
