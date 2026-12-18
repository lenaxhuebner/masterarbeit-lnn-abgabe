import pytest
import torch
from torch import nn

from src.models import (
    CausalResidualTemporalConv,
    CSICNNEncoder,
    EncoderTemporalClassifier,
    LSTMClassifier,
)


class RecordingTemporalModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.received: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None

    def forward(
        self,
        signals: torch.Tensor,
        delta_times: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.received = (signals, delta_times, lengths)
        return signals.mean(dim=(1, 2), keepdim=False).unsqueeze(-1)


def test_wrapper_encodes_frames_and_preserves_temporal_inputs() -> None:
    encoder = nn.Linear(6, 4)
    temporal_model = RecordingTemporalModel()
    model = EncoderTemporalClassifier(encoder, temporal_model)
    signals = torch.randn(3, 7, 6)
    delta_times = torch.rand(3, 7)
    lengths = torch.tensor([7, 5, 3])

    logits = model(signals, delta_times, lengths)

    assert logits.shape == (3, 1)
    assert temporal_model.received is not None
    encoded, received_delta_times, received_lengths = temporal_model.received
    torch.testing.assert_close(encoded, encoder(signals))
    assert received_delta_times is delta_times
    assert received_lengths is lengths


def test_csi_cnn_lstm_wrapper_forward_backward_and_padding() -> None:
    torch.manual_seed(1)
    model = EncoderTemporalClassifier(
        encoder=CSICNNEncoder(input_size=241, output_size=16),
        temporal_model=LSTMClassifier(
            input_size=16,
            hidden_size=8,
            num_classes=6,
            num_layers=1,
        ),
    )
    signals = torch.randn(2, 8, 241)
    changed_padding = signals.clone()
    changed_padding[1, 5:] = 1000.0
    delta_times = torch.rand(2, 8)
    lengths = torch.tensor([8, 5])

    logits = model(signals, delta_times, lengths)
    changed_logits = model(changed_padding, delta_times, lengths)
    logits.sum().backward()

    assert logits.shape == (2, 6)
    assert torch.isfinite(logits).all()
    torch.testing.assert_close(logits[1], changed_logits[1])
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_temporal_residual_conv_preserves_length_and_ignores_right_padding() -> None:
    torch.manual_seed(2)
    temporal_features = CausalResidualTemporalConv(
        feature_size=4,
        kernel_size=3,
        dropout=0.0,
    )
    features = torch.randn(2, 7, 4)
    changed_padding = features.clone()
    changed_padding[1, 4:] = 1000.0
    lengths = torch.tensor([7, 4])

    output = temporal_features(features, lengths)
    changed_output = temporal_features(changed_padding, lengths)

    assert output.shape == features.shape
    torch.testing.assert_close(output[1, :4], changed_output[1, :4])
    torch.testing.assert_close(output[1, 4:], torch.zeros_like(output[1, 4:]))


def test_wrapper_applies_temporal_features_before_temporal_model() -> None:
    encoder = nn.Linear(3, 4)
    temporal_features = CausalResidualTemporalConv(feature_size=4)
    temporal_model = RecordingTemporalModel()
    model = EncoderTemporalClassifier(
        encoder,
        temporal_model,
        temporal_feature_encoder=temporal_features,
    )
    signals = torch.randn(2, 6, 3)
    delta_times = torch.rand(2, 6)
    lengths = torch.tensor([6, 4])

    model(signals, delta_times, lengths)

    assert temporal_model.received is not None
    received, _, _ = temporal_model.received
    expected = temporal_features(encoder(signals), lengths)
    torch.testing.assert_close(received, expected)


@pytest.mark.parametrize(
    ("signals", "delta_times", "lengths", "message"),
    [
        (torch.randn(2, 6), torch.randn(2, 6), None, "signals must have shape"),
        (torch.randn(2, 6, 3), torch.randn(2, 5), None, "delta_times must have shape"),
        (torch.randn(2, 6, 3), torch.randn(2, 6), torch.tensor([6]), "one value per batch"),
    ],
)
def test_wrapper_rejects_incompatible_temporal_shapes(
    signals: torch.Tensor,
    delta_times: torch.Tensor,
    lengths: torch.Tensor | None,
    message: str,
) -> None:
    model = EncoderTemporalClassifier(nn.Linear(3, 2), RecordingTemporalModel())

    with pytest.raises(ValueError, match=message):
        model(signals, delta_times, lengths)
