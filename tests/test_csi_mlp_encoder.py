import pytest
import torch

from src.models import CSIDualMLPEncoder, CSIMLPEncoder


def test_csi_mlp_encoder_preserves_batch_and_frame_dimensions() -> None:
    torch.manual_seed(1)
    encoder = CSIMLPEncoder(input_size=241, hidden_size=16, output_size=32)
    signals = torch.randn(3, 17, 241)

    features = encoder(signals)
    features.sum().backward()

    assert features.shape == (3, 17, 32)
    assert torch.isfinite(features).all()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in encoder.parameters()
    )


def test_csi_mlp_encoder_processes_frames_independently() -> None:
    torch.manual_seed(2)
    encoder = CSIMLPEncoder(input_size=241, output_size=16)
    encoder.eval()
    signals = torch.randn(1, 6, 241)
    changed_later_frames = signals.clone()
    changed_later_frames[:, 3:] = 1000.0

    original = encoder(signals)
    changed = encoder(changed_later_frames)

    torch.testing.assert_close(original[:, :3], changed[:, :3])


def test_csi_mlp_encoder_rejects_wrong_subcarrier_count() -> None:
    encoder = CSIMLPEncoder(input_size=241)

    with pytest.raises(ValueError, match="Expected 241 subcarriers"):
        encoder(torch.randn(2, 5, 240))


@pytest.mark.parametrize("activation", ["relu", "tanh", "gelu", "silu"])
def test_csi_mlp_encoder_accepts_configured_activation(activation: str) -> None:
    encoder = CSIMLPEncoder(input_size=241, activation=activation)
    assert encoder(torch.randn(2, 3, 241)).shape == (2, 3, 32)


def test_csi_mlp_encoder_rejects_unknown_activation() -> None:
    with pytest.raises(ValueError, match="activation must be"):
        CSIMLPEncoder(activation="unknown")


def test_csi_mlp_encoder_can_use_one_linear_layer() -> None:
    encoder = CSIMLPEncoder(
        input_size=241,
        hidden_size=32,
        output_size=32,
        num_layers=1,
    )

    assert encoder(torch.randn(2, 3, 241)).shape == (2, 3, 32)
    assert sum(parameter.numel() for parameter in encoder.parameters()) == 7_744
    assert encoder.num_layers == 1


def test_csi_mlp_encoder_rejects_unsupported_layer_count() -> None:
    with pytest.raises(ValueError, match="num_layers must be 1 or 2"):
        CSIMLPEncoder(num_layers=3)


def test_dual_mlp_encoder_fuses_amplitude_and_phase_per_frame() -> None:
    torch.manual_seed(3)
    encoder = CSIDualMLPEncoder(
        input_size=482,
        hidden_size=32,
        branch_output_size=32,
        output_size=32,
    )
    signals = torch.randn(2, 7, 482)

    features = encoder(signals)
    features.sum().backward()

    assert features.shape == (2, 7, 32)
    assert all(parameter.grad is not None for parameter in encoder.parameters())


def test_dual_mlp_encoder_rejects_unpaired_features() -> None:
    with pytest.raises(ValueError, match="positive even"):
        CSIDualMLPEncoder(input_size=481)


def test_dual_mlp_encoder_supports_asymmetric_branches() -> None:
    encoder = CSIDualMLPEncoder(
        input_size=482,
        amplitude_output_size=32,
        phase_output_size=8,
        output_size=32,
    )

    assert encoder(torch.randn(2, 5, 482)).shape == (2, 5, 32)
    assert encoder.fusion[0].in_features == 40


def test_residual_phase_fusion_starts_as_amplitude_only() -> None:
    encoder = CSIDualMLPEncoder(
        input_size=482,
        amplitude_output_size=32,
        phase_output_size=16,
        output_size=32,
        fusion_mode="residual",
    )
    signals = torch.randn(2, 5, 482)

    expected = encoder.amplitude_encoder(signals[..., :241])
    actual = encoder(signals)

    torch.testing.assert_close(actual, expected)
    assert encoder.phase_scale is not None
    assert encoder.phase_scale.item() == 0.0
