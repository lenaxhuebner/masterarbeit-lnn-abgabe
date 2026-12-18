"""Separate frame-wise MLP branches for CSI amplitude and phase."""

import torch
from torch import nn

from .csi_mlp import CSIMLPEncoder


class CSIDualMLPEncoder(nn.Module):
    """Encode amplitude and phase separately before learned feature fusion.

    The input must contain all amplitude subcarriers first and the matching
    LRT-sanitized phase subcarriers second. Both branches preserve batch and
    time dimensions. Their outputs are concatenated and projected back to a
    fixed feature size so the temporal model remains directly comparable to
    the single-branch baseline.
    """

    def __init__(
        self,
        input_size: int = 482,
        hidden_size: int = 32,
        branch_output_size: int = 32,
        amplitude_output_size: int | None = None,
        phase_output_size: int | None = None,
        output_size: int = 32,
        dropout: float = 0.0,
        activation: str = "gelu",
        num_layers: int = 2,
        fusion_mode: str = "concatenate",
    ) -> None:
        super().__init__()
        if input_size <= 0 or input_size % 2 != 0:
            raise ValueError("input_size must be a positive even number")
        if branch_output_size <= 0:
            raise ValueError("branch_output_size must be greater than 0")
        if output_size <= 0:
            raise ValueError("output_size must be greater than 0")
        if fusion_mode not in ("concatenate", "residual"):
            raise ValueError("fusion_mode must be 'concatenate' or 'residual'")

        amplitude_output_size = amplitude_output_size or branch_output_size
        phase_output_size = phase_output_size or branch_output_size
        if amplitude_output_size <= 0 or phase_output_size <= 0:
            raise ValueError("branch output sizes must be greater than 0")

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
        self.subcarrier_count = input_size // 2
        self.output_size = output_size
        self.branch_output_size = branch_output_size
        self.amplitude_output_size = amplitude_output_size
        self.phase_output_size = phase_output_size
        self.fusion_mode = fusion_mode
        shared_branch_settings = {
            "input_size": self.subcarrier_count,
            "hidden_size": hidden_size,
            "dropout": dropout,
            "activation": activation,
            "num_layers": num_layers,
        }
        self.amplitude_encoder = CSIMLPEncoder(
            output_size=amplitude_output_size,
            **shared_branch_settings,
        )
        self.phase_encoder = CSIMLPEncoder(
            output_size=phase_output_size,
            **shared_branch_settings,
        )
        if fusion_mode == "concatenate":
            self.amplitude_projection = None
            self.phase_projection = None
            self.phase_scale = None
            self.fusion = nn.Sequential(
                nn.Linear(amplitude_output_size + phase_output_size, output_size),
                activations[activation](),
                nn.Dropout(dropout),
            )
        else:
            self.amplitude_projection = (
                nn.Identity()
                if amplitude_output_size == output_size
                else nn.Linear(amplitude_output_size, output_size)
            )
            self.phase_projection = nn.Linear(phase_output_size, output_size)
            # Der Lauf startet als reine Amplitudenvariante. Nur wenn der
            # Phasenzweig den Loss verbessert, bewegt sich alpha von null weg.
            self.phase_scale = nn.Parameter(torch.zeros(()))
            self.fusion = None

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        """Return one fused amplitude-phase feature vector per CSI frame."""
        if signals.ndim != 3:
            raise ValueError(
                "signals must have shape (batch, frames, amplitude_and_phase)"
            )
        if signals.shape[-1] != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} input features, got {signals.shape[-1]}"
            )

        amplitudes = signals[..., : self.subcarrier_count]
        phases = signals[..., self.subcarrier_count :]
        amplitude_features = self.amplitude_encoder(amplitudes)
        phase_features = self.phase_encoder(phases)
        if self.fusion_mode == "concatenate":
            assert self.fusion is not None
            return self.fusion(
                torch.cat((amplitude_features, phase_features), dim=-1)
            )
        assert self.amplitude_projection is not None
        assert self.phase_projection is not None
        assert self.phase_scale is not None
        return self.amplitude_projection(amplitude_features) + (
            self.phase_scale * self.phase_projection(phase_features)
        )
