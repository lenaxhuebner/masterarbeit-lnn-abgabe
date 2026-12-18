import torch

from src.models.cfc import CfCClassifier
from src.models.wimans_cfc import WiMANSCfC


def test_wimans_adapter_matches_project_cfc_after_original_preprocessing():
    """The adapter must implement the project's cell and last-state readout."""
    torch.manual_seed(39)
    adapter = WiMANSCfC((30, 270), (54,)).eval()
    project = CfCClassifier(input_size=270, hidden_size=512, num_classes=54,
                            backbone_units=128, backbone_layers=1).eval()
    project.cells[0].load_state_dict(adapter.layer_cfc.state_dict())
    project.classifier.load_state_dict(adapter.layer_linear.state_dict())
    signals = torch.randn(2, 30, 270)
    with torch.no_grad():
        pooled = adapter.layer_pooling(adapter.layer_norm(signals.transpose(1, 2))).transpose(1, 2)
        expected = project(pooled, torch.ones(2, 3))
        actual = adapter(signals)
        repeated = adapter(signals)
    assert actual.shape == (2, 54)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual, repeated)  # hidden state resets per call


def test_wimans_cfc_gradients_reach_time_gate_and_output():
    model = WiMANSCfC((30, 270), (54,))
    logits = model(torch.randn(2, 30, 270))
    targets = torch.zeros_like(logits)
    targets[:, 0] = 1
    torch.nn.functional.binary_cross_entropy_with_logits(logits, targets).backward()
    for parameter in (model.layer_cfc.time_a.weight, model.layer_cfc.ff1.weight,
                      model.layer_linear.weight, model.layer_norm.weight):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
