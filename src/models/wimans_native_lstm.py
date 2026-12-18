"""WiMANS LSTM on every received packet, without temporal pooling."""
from torch import nn
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence


class WiMANSNativeLSTM(nn.Module):
    def __init__(self, input_size=270, hidden_size=512, output_size=54):
        super().__init__()
        self.layer_norm = nn.BatchNorm1d(input_size)
        self.layer_lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.layer_linear = nn.Linear(hidden_size, output_size)

    def forward(self, signals, lengths):
        # Packing removes right-padding before both normalization and recurrence.
        packed = pack_padded_sequence(signals, lengths.cpu(), batch_first=True, enforce_sorted=False)
        normalized = PackedSequence(self.layer_norm(packed.data), packed.batch_sizes,
                                    packed.sorted_indices, packed.unsorted_indices)
        _, (hidden, _) = self.layer_lstm(normalized)
        return self.layer_linear(hidden[-1])
