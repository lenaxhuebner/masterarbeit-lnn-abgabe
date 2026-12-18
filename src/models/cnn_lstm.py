import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class CNNLSTMClassifier(nn.Module):
    """1D-CNN-LSTM hybrid model for HAR sequence classification."""

    def __init__(
        self,
        input_size: int = 6,
        cnn_channels: int = 32,
        kernel_size: int = 3,
        hidden_size: int = 32,
        num_classes: int = 6,
        num_layers: int = 2,
        activation: str = "relu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if cnn_channels <= 0:
            raise ValueError("cnn_channels must be greater than 0")
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd number")
        if num_layers <= 0:
            raise ValueError("num_layers must be greater than 0")

        if activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "tanh":
            self.activation = nn.Tanh()
        else:
            raise ValueError("activation must be 'relu' or 'tanh'")

        padding = kernel_size // 2
        # Die CNN-Stufen erkennen lokale Muster ueber benachbarte Messpunkte.
        # Durch symmetrisches Padding bleibt die Sequenzlaenge unveraendert.
        self.conv1 = nn.Conv1d(
            input_size,
            cnn_channels,
            kernel_size,
            padding=padding,
        )
        self.conv2 = nn.Conv1d(
            cnn_channels,
            cnn_channels,
            kernel_size,
            padding=padding,
        )
        self.dropout = nn.Dropout(dropout)

        # Das LSTM verarbeitet die lokalen CNN-Merkmale in zeitlicher Reihenfolge.
        self.lstm = nn.LSTM(
            input_size=cnn_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(
        self,
        signals: torch.Tensor,
        delta_times: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Wie die GRU nutzt diese Baseline die Reihenfolge, aber keine expliziten
        # Zeitabstaende. Fuer irregulaere Daten ist daher eine Interpolation
        # eine gesondert zu untersuchende Modellvariante.
        del delta_times

        batch_size, seq_len, _ = signals.shape
        if lengths is None:
            lengths = torch.full(
                (batch_size,),
                seq_len,
                dtype=torch.long,
                device=signals.device,
            )

        # Gepaddete Werte werden vor und zwischen den Faltungen auf null gesetzt.
        # Dadurch koennen sie die CNN-Merkmale echter Messpunkte nicht veraendern.
        valid_steps = (
            torch.arange(seq_len, device=signals.device).unsqueeze(0)
            < lengths.unsqueeze(1)
        )
        convolution_mask = valid_steps.unsqueeze(1).to(signals.dtype)

        features = signals.transpose(1, 2) * convolution_mask
        features = self.activation(self.conv1(features)) * convolution_mask
        features = self.dropout(features)
        features = self.activation(self.conv2(features)) * convolution_mask
        features = self.dropout(features).transpose(1, 2)

        packed_features = pack_padded_sequence(
            features,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden, _) = self.lstm(packed_features)
        return self.classifier(hidden[-1])
