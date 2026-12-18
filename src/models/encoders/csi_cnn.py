"""CNN encoder for the frequency profile of one CSI frame."""

import torch
from torch import nn


class CSICNNEncoder(nn.Module):
    """Encode each CSI frame without changing the temporal resolution.

    The input has shape ``(batch, frames, subcarriers)``. Convolutions operate
    only along the ordered subcarrier axis. Every frame is therefore encoded
    independently and the output keeps the shape ``(batch, frames, features)``.
    """

    def __init__(
        self,
        input_size: int = 241,
        output_size: int = 32,
        hidden_channels: tuple[int, ...] = (8, 16),
        kernel_size: int = 5,
        pooled_subcarriers: int = 8,
        dropout: float = 0.0,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        if input_size <= 0:
            raise ValueError("input_size must be greater than 0")
        if output_size <= 0:
            raise ValueError("output_size must be greater than 0")
        if not hidden_channels or any(value <= 0 for value in hidden_channels):
            raise ValueError("hidden_channels must contain positive values")
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd number")
        if pooled_subcarriers <= 0:
            raise ValueError("pooled_subcarriers must be greater than 0")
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
        self.hidden_channels = tuple(hidden_channels)
        self.kernel_size = kernel_size
        self.pooled_subcarriers = pooled_subcarriers
        self.activation = activation

        # Die Faltungen laufen nur entlang der Frequenzachse. stride=2
        # komprimiert dabei die Subtraegerrepraesentation innerhalb eines
        # Frames, entfernt aber keine Zeitpunkte aus der Sequenz.
        convolution_layers: list[nn.Module] = []
        input_channels = 1
        for output_channels in hidden_channels:
            convolution_layers.extend(
                [
                    nn.Conv1d(
                        input_channels,
                        output_channels,
                        kernel_size=kernel_size,
                        stride=2,
                        padding=kernel_size // 2,
                    ),
                    activations[activation](),
                ]
            )
            input_channels = output_channels
        convolution_layers.append(nn.AdaptiveAvgPool1d(pooled_subcarriers))
        self.convolutions = nn.Sequential(*convolution_layers)
        # Anders als ein globales Pooling behaelt die Unterteilung in mehrere
        # Frequenzbereiche grobe Positionsinformation der Subtraeger bei.
        self.projection = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels[-1] * pooled_subcarriers, output_size),
        )

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        """Return one encoded feature vector for every input frame."""
        if signals.ndim != 3:
            raise ValueError(
                "signals must have shape (batch, frames, subcarriers)"
            )
        batch_size, frame_count, subcarrier_count = signals.shape
        if subcarrier_count != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} subcarriers, got {subcarrier_count}"
            )

        # Batch- und Zeitdimension werden nur voruebergehend zusammengelegt,
        # damit Conv1d jeden Frame wie ein eigenes eindimensionales Signal
        # behandelt. Danach wird die urspruengliche Zeitachse wiederhergestellt.
        frames = signals.reshape(batch_size * frame_count, 1, subcarrier_count)
        encoded = self.projection(self.convolutions(frames))
        return encoded.reshape(batch_size, frame_count, self.output_size)
