"""CfC over all native WiMANS packets, retaining original packet intervals."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, PackedSequence
from ncps.torch import CfCCell


class WiMANSNativeCfC(nn.Module):
    def __init__(self, input_size=270, hidden_size=512, output_size=54):
        super().__init__()
        self.hidden_size = hidden_size
        self.layer_norm = nn.BatchNorm1d(input_size)
        self.layer_cfc = CfCCell(input_size, hidden_size, mode='default',
                                 backbone_activation='lecun_tanh', backbone_units=128,
                                 backbone_layers=1, backbone_dropout=0.0)
        self.layer_linear = nn.Linear(hidden_size, output_size)

    def forward(self, signals, lengths, delta_seconds):
        packed = pack_padded_sequence(signals, lengths.cpu(), batch_first=True, enforce_sorted=False)
        normalized = PackedSequence(self.layer_norm(packed.data), packed.batch_sizes,
                                    packed.sorted_indices, packed.unsorted_indices)
        sequence, _ = pad_packed_sequence(normalized, batch_first=True)
        hidden = signals.new_zeros(signals.shape[0], self.hidden_size)
        lengths_gpu = lengths.to(signals.device)
        for step in range(sequence.shape[1]):
            # Convert measured seconds to milliseconds; no nominal-rate inference.
            _, candidate = self.layer_cfc(sequence[:, step], hidden,
                                           delta_seconds[:, step:step + 1] * 1000.)
            hidden = torch.where((step < lengths_gpu).unsqueeze(1), candidate, hidden)
        return self.layer_linear(hidden)
