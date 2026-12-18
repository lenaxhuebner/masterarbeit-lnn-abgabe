"""MLP baseline encoder for individual CSI frames."""

import torch
from torch import nn


class CSIMLPEncoder(nn.Module):
    """Encode every CSI frame independently with fully connected layers.

    The MLP maps ``(batch, frames, subcarriers)`` to
    ``(batch, frames, features)``. In contrast to :class:`CSICNNEncoder`, it
    does not explicitly assume that neighboring subcarriers form local
    patterns.
    """

    def __init__(
        self,
        input_size: int = 241,
        hidden_size: int = 16,
        output_size: int = 32,
        dropout: float = 0.0,
        activation: str = "relu",
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        if input_size <= 0:
            raise ValueError("input_size must be greater than 0")
        if hidden_size <= 0:
            raise ValueError("hidden_size must be greater than 0")
        if output_size <= 0:
            raise ValueError("output_size must be greater than 0")
        if num_layers not in (1, 2):
            raise ValueError("num_layers must be 1 or 2")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        activations = {
            "relu": nn.ReLU,
            "tanh": nn.Tanh,
            "gelu": nn.GELU,
            "silu": nn.SiLU,
        }
        if activation not in activations:
            raise ValueError(
                "activation must be 'relu', 'tanh', 'gelu', or 'silu'"
            )

        self.input_size = input_size
        self.output_size = output_size
        self.num_layers = num_layers
        if num_layers == 1:
            # Direkte lineare Projektion ohne versteckte MLP-Schicht.
            self.layers = nn.Sequential(nn.Linear(input_size, output_size))
        else:
            self.layers = nn.Sequential(
                # Linear verarbeitet automatisch nur die letzte Dimension. Batch-
                # und Zeitachse bleiben deshalb vollstaendig erhalten.
                nn.Linear(input_size, hidden_size),
                activations[activation](),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, output_size),
            )

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        """Return one encoded feature vector for every input frame."""
        if signals.ndim != 3:
            raise ValueError(
                "signals must have shape (batch, frames, subcarriers)"
            )
        if signals.shape[-1] != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} subcarriers, got {signals.shape[-1]}"
            )

        # Jeder Frame wird mit denselben Gewichten von 241 CSI-Amplituden auf
        # die kompakte Merkmalsdimension abgebildet. Zwischen verschiedenen
        # Zeitpunkten findet im Encoder keine Informationsuebertragung statt.
        return self.layers(signals)
