"""Generate true PyTorch AutoNCP-CfC and LTC weights/gradient fixtures."""
import argparse
from importlib.metadata import version
import inspect
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from ncps.torch import WiredCfCCell, LTCCell
from ncps.wirings import AutoNCP, FullyConnected

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/wisdom/liquid_setup"


def fixture(cell, input_size, hidden_size, prefix, arrays, kind):
    x = torch.randn(4, input_size, requires_grad=True)
    h = torch.randn(4, hidden_size, requires_grad=True)
    dt = torch.tensor([[0.0], [0.000156], [0.0068], [0.355294]], requires_grad=True)
    if kind == "ltc":
        _, output = cell(x, h, dt.clamp_min(1e-6))
        gradient_target = output
    else:
        output, next_state = cell(x, h, dt)
        gradient_target = next_state
    probe = torch.randn_like(gradient_target)
    grads = torch.autograd.grad((gradient_target * probe).sum(), [x, h, dt])
    for key, value in [("input", x), ("hidden", h), ("dt", dt), ("output", output),
                       ("gradient_target", gradient_target), ("probe", probe)]:
        arrays[prefix + key] = value.detach().numpy()
    for key, value in zip(["input", "hidden", "dt"], grads):
        arrays[prefix + key + "_gradient"] = value.detach().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=int, choices=[48, 50], default=48)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    out = OUT if args.features == 48 else ROOT / "results/wisdom/liquid_setup_50x50"
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"ncp_reference_seed{args.seed}.npz").exists() or (out / f"ltc_reference_seed{args.seed}.npz").exists():
        raise RuntimeError("References already exist")
    torch.manual_seed(args.seed)
    ncp = WiredCfCCell(args.features, AutoNCP(70, 6, sparsity_level=0.2, seed=22222), mode="default")
    arrays = {k: v.detach().numpy() for k, v in ncp.state_dict().items()}
    fixture(ncp, args.features, 70, "fixture_", arrays, "ncp")
    sequence = torch.randn(3, 9, args.features)
    dt = torch.rand(3, 9, 1) * .1
    dt[:, 0] = 0
    h = torch.zeros(3, 70)
    with torch.no_grad():
        for t in range(9):
            output, h = ncp(sequence[:, t], h, dt[:, t])
    arrays.update(sequence=sequence.numpy(), sequence_dt=dt.numpy(), sequence_output=output.numpy())
    np.savez(out / f"ncp_reference_seed{args.seed}.npz", **arrays)
    ncp_info = {"units": 70, "outputs": 6, "layer_sizes": ncp.layer_sizes,
                "wiring_seed": 22222, "sparsity_level": .2,
                "parameters_total_including_masks": sum(p.numel() for p in ncp.parameters()),
                "parameters_trainable": sum(p.numel() for p in ncp.parameters() if p.requires_grad)}
    torch.manual_seed(args.seed)
    cells = [LTCCell(FullyConnected(h), in_features=i, ode_unfolds=6,
                     implicit_param_constraints=True) for i, h in [(args.features, 70), (70, 35)]]
    classifier = nn.Linear(35, 6)
    arrays = {f"cell{index}.{k}": v.detach().numpy() for index, c in enumerate(cells) for k, v in c.state_dict().items()}
    arrays.update(classifier_weight=classifier.weight.detach().numpy(), classifier_bias=classifier.bias.detach().numpy())
    for index, (c, i, h) in enumerate(zip(cells, [args.features, 70], [70, 35])):
        fixture(c, i, h, f"fixture{index}_", arrays, "ltc")
    sequence = torch.randn(3, 9, args.features)
    dt = torch.rand(3, 9, 1) * .1
    dt[:, 0] = 0
    hidden = [torch.zeros(3, h) for h in [70, 35]]
    with torch.no_grad():
        for t in range(9):
            value = sequence[:, t]
            for index, c in enumerate(cells):
                _, hidden[index] = c(value, hidden[index], dt[:, t].clamp_min(1e-6))
                value = hidden[index]  # Match src/models/ltc.py: use state, not affine mapped output.
    arrays.update(sequence=sequence.numpy(), sequence_dt=dt.numpy(), sequence_output=hidden[-1].numpy())
    np.savez(out / f"ltc_reference_seed{args.seed}.npz", **arrays)
    modules = [*cells, classifier]
    ltc_info = {"hidden_sizes": [70, 35], "ode_unfolds": 6, "implicit_param_constraints": True,
                "min_delta_seconds": 1e-6, "propagated_value": "raw state as in project LTCClassifier",
                "parameters_total_including_masks": sum(p.numel() for m in modules for p in m.parameters()),
                "parameters_trainable": sum(p.numel() for m in modules for p in m.parameters() if p.requires_grad)}
    for name, cls in [("wired_cfc", WiredCfCCell), ("ltc", LTCCell)]:
        (out / f"{name}_torch_snapshot_seed{args.seed}.py").write_text(inspect.getsource(cls))
    (out / f"references_seed{args.seed}.json").write_text(json.dumps({"seed": args.seed, "features": args.features, "torch": torch.__version__, "ncps": version("ncps"),
        "time_unit": "seconds", "ncp": ncp_info, "ltc": ltc_info}, indent=2) + "\n")
    print(json.dumps({"ncp": ncp_info, "ltc": ltc_info}, indent=2))


if __name__ == "__main__":
    main()
