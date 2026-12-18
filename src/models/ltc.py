import torch
from ncps.torch import LTCCell
from ncps.wirings import FullyConnected
from torch import nn


class LTCClassifier(nn.Module):
    """Official ncps LTC model for toy HAR classification.

    The ncps LTCCell numerically unfolds the LTC ordinary differential
    equation between two measurements. This wrapper adds sequence processing,
    padding masks, stacked layers, and the final activity classifier.
    """

    def __init__(
        self,
        input_size: int = 6,
        hidden_size: int = 32,
        num_classes: int = 6,
        num_layers: int = 1,
        ode_unfolds: int = 6,
    ) -> None:
        super().__init__()
        if num_layers <= 0:
            raise ValueError("num_layers must be greater than 0")
        if ode_unfolds <= 0:
            raise ValueError("ode_unfolds must be greater than 0")

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.ode_unfolds = ode_unfolds
        self.cells = nn.ModuleList(
            [
                LTCCell(
                    wiring=FullyConnected(hidden_size),
                    in_features=input_size if layer_idx == 0 else hidden_size,
                    ode_unfolds=ode_unfolds,
                    implicit_param_constraints=True,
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
            valid_step = (step_idx < lengths).unsqueeze(-1)

            # Die offizielle LTC-Zelle teilt intern durch elapsed_time.
            # Am ersten Messpunkt ist delta_t=0; ein kleines Epsilon bildet
            # "praktisch keine vergangene Zeit" ohne Division durch null ab.
            elapsed_time = (
                delta_times[:, step_idx].unsqueeze(-1).clamp_min(1e-6)
            )
            layer_input = signals[:, step_idx]

            for layer_idx, cell in enumerate(self.cells):
                previous_hidden = hidden_states[layer_idx]
                _, candidate_hidden = cell(
                    inputs=layer_input,
                    states=previous_hidden,
                    elapsed_time=elapsed_time,
                )
                hidden_states[layer_idx] = torch.where(
                    valid_step,
                    candidate_hidden,
                    previous_hidden,
                )
                layer_input = hidden_states[layer_idx]

        return self.classifier(hidden_states[-1])
