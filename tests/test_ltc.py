import torch

from src.models import LTCClassifier


def test_ltc_forward_and_backward_are_finite() -> None:
    torch.manual_seed(1)
    model = LTCClassifier(
        input_size=6,
        hidden_size=8,
        num_classes=6,
        ode_unfolds=3,
    )
    signals = torch.randn(4, 7, 6)
    delta_times = torch.full((4, 7), 0.1)
    delta_times[:, 0] = 0.0
    lengths = torch.tensor([7, 6, 5, 4])

    logits = model(signals, delta_times, lengths)
    logits.sum().backward()

    assert logits.shape == (4, 6)
    assert torch.isfinite(logits).all()
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_ltc_ignores_padded_values() -> None:
    torch.manual_seed(2)
    model = LTCClassifier(
        input_size=6,
        hidden_size=8,
        num_classes=6,
        ode_unfolds=3,
    )
    signals = torch.randn(1, 7, 6)
    changed_padding = signals.clone()
    changed_padding[:, 4:] = 1000.0
    delta_times = torch.full((1, 7), 0.1)
    delta_times[:, 0] = 0.0
    lengths = torch.tensor([4])

    original_logits = model(signals, delta_times, lengths)
    changed_logits = model(changed_padding, delta_times, lengths)

    torch.testing.assert_close(original_logits, changed_logits)
