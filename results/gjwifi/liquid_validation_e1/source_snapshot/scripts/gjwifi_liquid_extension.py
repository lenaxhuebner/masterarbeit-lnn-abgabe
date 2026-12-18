"""LTC/AutoNCP extension preserving the GJWiFi encoder and CfC readout."""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from ncps.torch import LTCCell, WiredCfCCell
from ncps.wirings import AutoNCP, FullyConnected

from src.models.cfc import CfCClassifier
from src.models.encoders.csi_mlp import CSIMLPEncoder
from src.models.encoder_temporal import EncoderTemporalClassifier


class LiquidTemporal(nn.Module):
    _summarize_sequence = CfCClassifier._summarize_sequence

    def __init__(self, kind, hidden_size=128, input_size=32, num_classes=6,
                 constant_dt=None, checkpoint_steps=True):
        super().__init__()
        self.kind = kind
        self.hidden_size = hidden_size
        self.aggregation = "last_attention_max_attention_std"
        self.checkpoint_steps = checkpoint_steps
        # Always register the same buffer so paired state dictionaries match.
        self.register_buffer("nominal_dt", torch.tensor(float(constant_dt or 0)))
        self.constant_time = constant_dt is not None
        if kind == "ltc":
            self.cell = LTCCell(in_features=input_size, wiring=FullyConnected(hidden_size),
                                ode_unfolds=6, implicit_param_constraints=True)
        elif kind == "cfc_autoncp":
            # Motor size is a latent output size, not the six activity logits.
            # Aggregate the complete hidden vector, preserving readout width 128.
            self.cell = WiredCfCCell(input_size,
                AutoNCP(hidden_size, 32, sparsity_level=.2, seed=22222), mode="default")
        else:
            raise ValueError(kind)
        self.attention = nn.Linear(hidden_size, 1)
        self.classifier = nn.Linear(4 * hidden_size, num_classes)

    def _step(self, inputs, hidden, elapsed):
        if self.kind == "ltc":
            return self.cell(inputs, hidden, elapsed.clamp_min(1e-6))[1]
        return self.cell(inputs, hidden, elapsed)[1]

    def forward(self, signals, delta_times, lengths=None):
        batch, steps, _ = signals.shape
        if lengths is None:
            lengths = torch.full((batch,), steps, dtype=torch.long, device=signals.device)
        else:
            lengths = lengths.to(signals.device)
        hidden = signals.new_zeros(batch, self.hidden_size)
        outputs = []
        for t in range(steps):
            elapsed = delta_times[:, t:t+1]
            if self.constant_time:
                elapsed = torch.ones_like(elapsed) * self.nominal_dt if t else torch.zeros_like(elapsed)
            if self.kind == "ltc" and self.checkpoint_steps and self.training and torch.is_grad_enabled():
                candidate = checkpoint(self._step, signals[:, t], hidden, elapsed,
                                       use_reentrant=False)
            else:
                candidate = self._step(signals[:, t], hidden, elapsed)
            hidden = torch.where((t < lengths).unsqueeze(1), candidate, hidden)
            outputs.append(hidden)
        summary = self._summarize_sequence(torch.stack(outputs, 1), hidden, lengths)
        return self.classifier(summary)


def build_model(kind, constant_dt=None, hidden_size=128, checkpoint_steps=True):
    encoder = CSIMLPEncoder(input_size=90, hidden_size=64, output_size=32,
                            dropout=.1, activation="gelu", num_layers=2)
    temporal = LiquidTemporal(kind, hidden_size=hidden_size, constant_dt=constant_dt,
                              checkpoint_steps=checkpoint_steps)
    model = EncoderTemporalClassifier(encoder, temporal)
    model.experiment_metadata = {
        "extension": "gjwifi_e1_liquid_validation", "time_mode": "constant" if constant_dt else "real",
        "constant_dt_seconds": constant_dt, "aggregation": temporal.aggregation,
        "hidden_representation": "complete recurrent state", "hidden_size": hidden_size,
        "autoncp_motor_size": 32 if kind == "cfc_autoncp" else None,
        "wiring_seed": 22222 if kind == "cfc_autoncp" else None,
        "sparsity_level": .2 if kind == "cfc_autoncp" else None,
        "ode_unfolds": 6 if kind == "ltc" else None,
        "ltc_zero_dt_epsilon": 1e-6 if kind == "ltc" else None,
        "ltc_gradient_checkpointing": checkpoint_steps if kind == "ltc" else False,
    }
    return model
