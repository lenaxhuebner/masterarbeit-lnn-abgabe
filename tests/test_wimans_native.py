import torch
import numpy as np
import pytest

from src.models.wimans_native_lstm import WiMANSNativeLSTM
from scripts.prepare_wimans_native import packet_times


def test_native_lstm_ignores_padding_and_keeps_batch_order():
    torch.manual_seed(39)
    model = WiMANSNativeLSTM(input_size=3, hidden_size=5, output_size=9).eval()
    signals = torch.randn(2, 7, 3)
    lengths = torch.tensor([4, 7])
    changed = signals.clone()
    changed[0, 4:] = 100000
    with torch.no_grad():
        batch = model(signals, lengths)
        altered = model(changed, lengths)
        single = model(signals[:1, :4], torch.tensor([4]))
    torch.testing.assert_close(batch, altered)
    torch.testing.assert_close(batch[:1], single)


def test_native_lstm_backward_through_packed_sequence():
    model = WiMANSNativeLSTM(input_size=3, hidden_size=5, output_size=9)
    model(torch.randn(2, 7, 3), torch.tensor([4, 7])).square().mean().backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_packet_times_preserve_jitter_and_unwrap_uint32():
    raw, seconds = packet_times([2 ** 32 - 100, 50, 250])
    assert raw.dtype == np.uint32
    np.testing.assert_allclose(seconds, [0, .000150, .000350])
    _, signed_crossing = packet_times([2 ** 31 - 10, -(2 ** 31) + 10])
    np.testing.assert_allclose(signed_crossing, [0, .000020])
    with pytest.raises(ValueError, match='backward'):
        packet_times([1000, 900])
