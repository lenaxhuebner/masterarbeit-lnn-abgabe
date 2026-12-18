import torch

from src.models.cfc import CfCClassifier


def test_cfc_full_summary_returns_class_logits() -> None:
    model = CfCClassifier(
        input_size=5,
        hidden_size=7,
        num_classes=3,
        num_layers=2,
        backbone_units=8,
        aggregation="last_attention_max_attention_std",
    )

    logits = model(
        torch.randn(2, 6, 5),
        torch.full((2, 6), 0.01),
        torch.tensor([6, 4]),
    )

    assert logits.shape == (2, 3)
    assert model.classifier.in_features == 4 * 7


def test_cfc_full_summary_ignores_padded_values() -> None:
    torch.manual_seed(5)
    model = CfCClassifier(
        input_size=3,
        hidden_size=4,
        num_classes=2,
        backbone_units=8,
        aggregation="last_attention_max_attention_std",
    ).eval()
    signals = torch.randn(1, 5, 3)
    altered = signals.clone()
    altered[:, 3:] = 1000.0
    delta_times = torch.full((1, 5), 0.01)
    lengths = torch.tensor([3])

    with torch.no_grad():
        expected = model(signals, delta_times, lengths)
        actual = model(altered, delta_times, lengths)

    torch.testing.assert_close(actual, expected)
