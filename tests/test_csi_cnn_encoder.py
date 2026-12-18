import pytest
import torch

from src.models import CSICNNEncoder


def test_csi_cnn_encoder_preserves_batch_and_frame_dimensions() -> None:
    torch.manual_seed(1)
    encoder = CSICNNEncoder(input_size=241, output_size=32)
    signals = torch.randn(3, 17, 241)

    features = encoder(signals)
    features.sum().backward()

    assert features.shape == (3, 17, 32)
    assert torch.isfinite(features).all()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in encoder.parameters()
    )


def test_csi_cnn_encoder_processes_frames_independently() -> None:
    torch.manual_seed(2)
    encoder = CSICNNEncoder(input_size=241, output_size=16)
    encoder.eval()
    signals = torch.randn(1, 6, 241)
    changed_later_frames = signals.clone()
    changed_later_frames[:, 3:] = 1000.0

    original = encoder(signals)
    changed = encoder(changed_later_frames)

    # Aenderungen an spaeteren Frames duerfen die ersten Frames nicht
    # beeinflussen: Der Encoder faltet nicht entlang der Zeitachse.
    torch.testing.assert_close(original[:, :3], changed[:, :3])


def test_csi_cnn_encoder_rejects_wrong_subcarrier_count() -> None:
    encoder = CSICNNEncoder(input_size=241)

    with pytest.raises(ValueError, match="Expected 241 subcarriers"):
        encoder(torch.randn(2, 5, 240))


@pytest.mark.parametrize("hidden_channels", [(16,), (8, 16), (8, 16, 32)])
def test_csi_cnn_encoder_supports_configurable_depth(
    hidden_channels: tuple[int, ...],
) -> None:
    encoder = CSICNNEncoder(
        input_size=241,
        output_size=32,
        hidden_channels=hidden_channels,
        kernel_size=3,
        pooled_subcarriers=4,
    )

    assert encoder(torch.randn(2, 5, 241)).shape == (2, 5, 32)
    assert encoder.hidden_channels == hidden_channels
    assert encoder.kernel_size == 3
    assert encoder.pooled_subcarriers == 4


def test_csi_cnn_encoder_rejects_invalid_structure() -> None:
    with pytest.raises(ValueError, match="hidden_channels"):
        CSICNNEncoder(hidden_channels=())
    with pytest.raises(ValueError, match="positive odd"):
        CSICNNEncoder(kernel_size=4)


@pytest.mark.parametrize(
    ("activation", "activation_type"),
    [("relu", torch.nn.ReLU), ("gelu", torch.nn.GELU), ("tanh", torch.nn.Tanh)],
)
def test_csi_cnn_encoder_supports_configurable_activation(
    activation: str,
    activation_type: type[torch.nn.Module],
) -> None:
    encoder = CSICNNEncoder(
        hidden_channels=(8, 16),
        activation=activation,
    )

    assert sum(isinstance(layer, activation_type) for layer in encoder.convolutions) == 2
    assert encoder.activation == activation


def test_csi_cnn_encoder_rejects_unknown_activation() -> None:
    with pytest.raises(ValueError, match="activation must be"):
        CSICNNEncoder(activation="unknown")
