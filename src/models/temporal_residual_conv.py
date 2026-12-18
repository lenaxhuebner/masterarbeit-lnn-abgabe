"""Causal residual convolutions over encoded CSI frame sequences."""

import torch
from torch import nn
from torch.nn import functional as F


class CausalResidualTemporalConv(nn.Module):
    """Extract short-term patterns without changing sequence length.

    The block operates after the frame encoder.  Its convolutions move only
    along the observation axis and use left padding, so output frame ``t``
    depends on the current and preceding encoded frames, never on future or
    padded frames.  A residual connection preserves the original frame
    representation for the downstream LSTM/CfC/LTC model.
    """

    def __init__(
        self,
        feature_size: int,
        kernel_size: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if feature_size <= 0:
            raise ValueError("feature_size must be greater than 0")
        if kernel_size <= 0:
            raise ValueError("kernel_size must be greater than 0")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.feature_size = feature_size
        self.kernel_size = kernel_size
        self.left_padding = kernel_size - 1
        self.conv1 = nn.Conv1d(feature_size, feature_size, kernel_size)
        self.conv2 = nn.Conv1d(feature_size, feature_size, kernel_size)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def _causal_convolution(
        self,
        convolution: nn.Conv1d,
        features: torch.Tensor,
    ) -> torch.Tensor:
        return convolution(F.pad(features, (self.left_padding, 0)))

    def forward(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if features.ndim != 3:
            raise ValueError(
                "features must have shape (batch, frames, feature_size)"
            )
        if features.shape[-1] != self.feature_size:
            raise ValueError(
                f"Expected {self.feature_size} features, got {features.shape[-1]}"
            )
        if lengths is not None and (
            lengths.ndim != 1 or lengths.shape[0] != features.shape[0]
        ):
            raise ValueError("lengths must contain one value per batch item")

        # Conv1d expects channels before time.  Left-only padding makes both
        # convolutions causal and stride=1 preserves every observation.
        temporal = features.transpose(1, 2)
        temporal = self._causal_convolution(self.conv1, temporal)
        temporal = self.dropout(self.activation(temporal))
        temporal = self._causal_convolution(self.conv2, temporal)
        temporal = self.dropout(temporal).transpose(1, 2)
        output = features + temporal

        if lengths is not None:
            steps = torch.arange(features.shape[1], device=features.device)
            valid = steps.unsqueeze(0) < lengths.to(features.device).unsqueeze(1)
            output = output * valid.unsqueeze(-1).to(output.dtype)
        return output
