import torch
from torch import nn


class LiquidTimeConstantCell(nn.Module):
    """Small continuous-time recurrent cell with input-dependent time constants."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        if activation == "tanh":
            self.activation = torch.tanh
        elif activation == "relu":
            self.activation = torch.relu
        else:
            raise ValueError("activation must be 'tanh' or 'relu'")

        self.input_layer = nn.Linear(input_size, hidden_size)
        self.recurrent_layer = nn.Linear(hidden_size, hidden_size, bias=False)
        self.tau_layer = nn.Linear(input_size + hidden_size, hidden_size)

    def forward(
        self,
        inputs: torch.Tensor,
        hidden: torch.Tensor,
        delta_t: torch.Tensor,
    ) -> torch.Tensor:
        candidate = self.activation(
            self.input_layer(inputs) + self.recurrent_layer(hidden)
        )

        tau_input = torch.cat([inputs, hidden], dim=-1)
        tau = torch.nn.functional.softplus(self.tau_layer(tau_input)) + 1e-3

        # Kleine delta_t fuehren zu kleinen Updates, grosse delta_t zu
        # staerkeren Bewegungen in Richtung des Kandidatenzustands.
        alpha = 1.0 - torch.exp(-delta_t.unsqueeze(-1) / tau)
        return hidden + alpha * (candidate - hidden)


class LiquidTimeConstantClassifier(nn.Module):
    """Minimal LNN-style classifier that uses irregular sampling intervals."""

    def __init__(
        self,
        input_size: int = 6,
        hidden_size: int = 64,
        num_classes: int = 6,
        num_layers: int = 1,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        if num_layers <= 0:
            raise ValueError("num_layers must be greater than 0")

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.cells = nn.ModuleList(
            [
                LiquidTimeConstantCell(
                    input_size=input_size if layer_idx == 0 else hidden_size,
                    hidden_size=hidden_size,
                    activation=activation,
                )
                for layer_idx in range(num_layers)
            ]
        )
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(
        self,
        signals: torch.Tensor,
        delta_times: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # signals: (batch_size, seq_len, input_size)
        # delta_times: (batch_size, seq_len)
        batch_size, seq_len, _ = signals.shape
        hidden_states = [
            signals.new_zeros(batch_size, self.hidden_size)
            for _ in range(self.num_layers)
        ]
        if lengths is None:
            lengths = torch.full(
                (batch_size,),
                seq_len,
                dtype=torch.long,
                device=signals.device,
            )

        for step_idx in range(seq_len):
            # Ein Batch kann unterschiedlich lange Signale enthalten. Diese Maske
            # ist nur fuer die an diesem Schritt noch aktiven Signale True.
            valid_step = (step_idx < lengths).unsqueeze(-1)
            layer_input = signals[:, step_idx]
            for layer_idx, cell in enumerate(self.cells):
                previous_hidden = hidden_states[layer_idx]
                candidate_hidden = cell(
                    inputs=layer_input,
                    hidden=previous_hidden,
                    delta_t=delta_times[:, step_idx],
                )
                hidden_states[layer_idx] = torch.where(
                    # Padding darf den zuletzt berechneten Zustand nicht aendern.
                    valid_step,
                    candidate_hidden,
                    previous_hidden,
                )
                layer_input = hidden_states[layer_idx]

        return self.classifier(hidden_states[-1])
