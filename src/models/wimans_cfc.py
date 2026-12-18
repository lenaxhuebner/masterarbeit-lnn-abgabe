"""CfC replacement for the recurrent layer of the official WiMANS baseline."""
from torch import nn
from ncps.torch import CfCCell


class WiMANSCfC(nn.Module):
    """Keep baseline normalization, pooling, last-state readout and output head.

    Time is measured in pooled steps (dt=1), not seconds. As in the baseline,
    left-padded samples are processed without a mask. Each window starts at zero.
    """

    def __init__(self, var_x_shape, var_y_shape):
        super().__init__()
        self.hidden_size = 512
        self.layer_norm = nn.BatchNorm1d(var_x_shape[-1])
        self.layer_pooling = nn.AvgPool1d(10, 10)
        self.layer_cfc = CfCCell(
            input_size=var_x_shape[-1], hidden_size=self.hidden_size,
            mode='default', backbone_activation='lecun_tanh',
            backbone_units=128, backbone_layers=1, backbone_dropout=0.0,
        )
        self.layer_linear = nn.Linear(self.hidden_size, var_y_shape[-1])

    def forward(self, signals):
        sequence = self.layer_pooling(self.layer_norm(signals.transpose(1, 2))).transpose(1, 2)
        hidden = signals.new_zeros(signals.shape[0], self.hidden_size)
        for step in range(sequence.shape[1]):
            _, hidden = self.layer_cfc(sequence[:, step], hidden, 1.0)
        return self.layer_linear(hidden)
