import pytest
import torch

from src.models import LSTMClassifier


def test_lstm_forward_and_backward_are_finite() -> None:
    torch.manual_seed(1)
    model = LSTMClassifier(
        input_size=6,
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


def test_lstm_ignores_padded_values() -> None:
    torch.manual_seed(2)
    model = LSTMClassifier(
        input_size=6,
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


def test_lstm_summary_aggregation_is_finite_and_ignores_padding() -> None:
    torch.manual_seed(3)
    model = LSTMClassifier(
        input_size=6,
        hidden_size=8,
        num_classes=6,
        num_layers=2,
        aggregation="last_attention_max_std",
        classifier_hidden_size=12,
    )
    signals = torch.randn(2, 8, 6)
    changed_padding = signals.clone()
    changed_padding[0, 5:] = 1000.0
    changed_padding[1, 1:] = -1000.0
    delta_times = torch.full((2, 8), 0.1)
    lengths = torch.tensor([5, 1])

    original_logits = model(signals, delta_times, lengths)
    changed_logits = model(changed_padding, delta_times, lengths)
    original_logits.sum().backward()

    assert original_logits.shape == (2, 6)
    assert torch.isfinite(original_logits).all()
    torch.testing.assert_close(original_logits, changed_logits)
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_lstm_rejects_unknown_aggregation() -> None:
    with pytest.raises(ValueError, match="aggregation must be"):
        LSTMClassifier(aggregation="unknown")


@pytest.mark.parametrize(
    ("aggregation", "summary_parts"),
    (("attention", 1), ("last_attention", 2)),
)
def test_lstm_supports_compact_attention_aggregations(
    aggregation: str,
    summary_parts: int,
) -> None:
    model = LSTMClassifier(
        input_size=6,
        hidden_size=8,
        num_classes=6,
        aggregation=aggregation,
        classifier_hidden_size=12,
    )
    logits = model(
        torch.randn(3, 7, 6),
        lengths=torch.tensor([7, 5, 3]),
    )

    assert logits.shape == (3, 6)
    assert model.classifier[0].in_features == summary_parts * 8


def test_lstm_last_state_can_use_mlp_classifier() -> None:
    model = LSTMClassifier(
        input_size=6,
        hidden_size=8,
        num_classes=6,
        aggregation="last",
        classifier_hidden_size=12,
    )

    logits = model(torch.randn(3, 7, 6), lengths=torch.tensor([7, 5, 3]))

    assert logits.shape == (3, 6)
    assert model.attention is None
    assert model.classifier[0].in_features == 8


def test_lstm_can_attention_weight_standard_deviation() -> None:
    model = LSTMClassifier(
        input_size=1,
        hidden_size=1,
        num_classes=2,
        aggregation="last_attention_max_attention_std",
    )
    assert model.attention is not None
    with torch.no_grad():
        model.attention.weight.fill_(1.0)
        model.attention.bias.zero_()

    outputs = torch.tensor([[[0.0], [2.0], [1000.0]]])
    summary = model._summarize_sequence(
        outputs,
        last_hidden=torch.tensor([[2.0]]),
        lengths=torch.tensor([2]),
    )
    weights = torch.softmax(torch.tensor([0.0, 2.0]), dim=0)
    mean = weights[0] * 0.0 + weights[1] * 2.0
    expected_std = torch.sqrt(
        weights[0] * (0.0 - mean).square()
        + weights[1] * (2.0 - mean).square()
        + 1e-8
    )

    torch.testing.assert_close(summary[0, -1], expected_std)


def test_bidirectional_lstm_combines_both_directions_and_ignores_padding() -> None:
    torch.manual_seed(4)
    model = LSTMClassifier(
        input_size=6,
        hidden_size=5,
        num_classes=6,
        num_layers=2,
        aggregation="last_attention_max_attention_std",
        bidirectional=True,
    )
    signals = torch.randn(2, 8, 6)
    changed_padding = signals.clone()
    changed_padding[0, 5:] = 1000.0
    changed_padding[1, 3:] = -1000.0
    lengths = torch.tensor([5, 3])

    original_logits = model(signals, lengths=lengths)
    changed_logits = model(changed_padding, lengths=lengths)
    original_logits.sum().backward()

    assert original_logits.shape == (2, 6)
    assert model.representation_size == 10
    assert model.attention is not None
    assert model.attention.in_features == 10
    assert model.classifier.in_features == 40
    torch.testing.assert_close(original_logits, changed_logits)
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
