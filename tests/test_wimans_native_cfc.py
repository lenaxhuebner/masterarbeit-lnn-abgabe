import torch

from src.models.wimans_native_cfc import WiMANSNativeCfC


def test_native_cfc_excludes_padding_and_resets_state():
    torch.manual_seed(39)
    model = WiMANSNativeCfC(input_size=3, hidden_size=5, output_size=9).eval()
    x = torch.randn(2, 7, 3)
    lengths = torch.tensor([4, 7])
    dt = torch.full((2, 7), .001)
    changed = x.clone()
    changed[0, 4:] = 1e6
    with torch.no_grad():
        original = model(x, lengths, dt)
        masked = model(changed, lengths, dt)
        single = model(x[:1, :4], lengths[:1], dt[:1, :4])
    torch.testing.assert_close(original, masked)
    torch.testing.assert_close(original[:1], single)


def test_native_cfc_time_gradients_only_for_real_packets():
    model = WiMANSNativeCfC(input_size=3, hidden_size=5, output_size=9)
    dt = torch.full((2, 7), .001, requires_grad=True)
    output = model(torch.randn(2, 7, 3), torch.tensor([4, 7]), dt)
    output.square().mean().backward()
    assert dt.grad is not None and torch.isfinite(dt.grad).all()
    assert dt.grad[0, :4].abs().sum() > 0
    assert dt.grad[0, 4:].abs().sum() == 0
