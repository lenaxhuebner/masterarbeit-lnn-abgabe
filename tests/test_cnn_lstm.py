import torch

from src.models import CNNLSTMClassifier


def test_cnn_lstm_forward_and_backward_are_finite() -> None:
    torch.manual_seed(1)
    model = CNNLSTMClassifier(
        input_size=6,
        cnn_channels=8,
        hidden_size=8,
        num_classes=6,
        num_layers=2,
    )
    signals = torch.randn(4, 9, 6)
    delta_times = torch.full((4, 9), 0.1)
    lengths = torch.tensor([9, 8, 6, 4])

    logits = model(signals, delta_times, lengths)
    logits.sum().backward()

    assert logits.shape == (4, 6)
    assert torch.isfinite(logits).all()
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_cnn_lstm_ignores_padded_values() -> None:
    torch.manual_seed(2)
    model = CNNLSTMClassifier(
        input_size=6,
        cnn_channels=8,
        hidden_size=8,
        num_classes=6,
    )
    signals = torch.randn(1, 8, 6)
    changed_padding = signals.clone()
    changed_padding[:, 5:] = 1000.0
    delta_times = torch.full((1, 8), 0.1)
    lengths = torch.tensor([5])

    original_logits = model(signals, delta_times, lengths)
    changed_logits = model(changed_padding, delta_times, lengths)

    torch.testing.assert_close(original_logits, changed_logits)
