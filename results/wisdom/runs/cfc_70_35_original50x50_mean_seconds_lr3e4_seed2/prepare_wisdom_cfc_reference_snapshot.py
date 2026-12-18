"""Save actual ncps.torch CfC weights and forward/gradient parity fixtures."""
import argparse
from importlib.metadata import version
import inspect
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from ncps.torch import CfCCell

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/wisdom/cfc_setup"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=int, choices=[48, 50], default=48)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    out = OUT if args.features == 48 else ROOT / "results/wisdom/cfc_setup_50x50"
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"torch_reference_seed{args.seed}.npz"
    if target.exists():
        raise RuntimeError("Reference already exists")
    torch.manual_seed(args.seed)
    cells = [CfCCell(i, h, mode="default", backbone_activation="lecun_tanh",
                     backbone_units=64, backbone_layers=1, backbone_dropout=0.0)
             for i, h in [(args.features, 70), (70, 35)]]
    classifier = nn.Linear(35, 6)
    arrays = {}
    for index, cell in enumerate(cells):
        for name, layer in [("backbone", cell.backbone[0]), ("ff1", cell.ff1), ("ff2", cell.ff2),
                            ("time_a", cell.time_a), ("time_b", cell.time_b)]:
            arrays[f"cell{index}_{name}_weight"] = layer.weight.detach().numpy()
            arrays[f"cell{index}_{name}_bias"] = layer.bias.detach().numpy()
        x = torch.randn(4, cell.input_size, requires_grad=True)
        hidden = torch.randn(4, cell.hidden_size, requires_grad=True)
        dt = torch.tensor([[0.0], [0.000156], [0.0068], [0.355294]], requires_grad=True)
        probe = torch.randn(4, cell.hidden_size)
        output, _ = cell(x, hidden, dt)
        grads = torch.autograd.grad((output * probe).sum(), [x, hidden, dt])
        for key, value in [("input", x), ("hidden", hidden), ("dt", dt), ("output", output), ("probe", probe)]:
            arrays[f"cell{index}_{key}"] = value.detach().numpy()
        for key, value in zip(["input", "hidden", "dt"], grads):
            arrays[f"cell{index}_{key}_gradient"] = value.detach().numpy()
    sequence = torch.randn(3, 13, args.features)
    dt = torch.rand(3, 13, 1) * 0.1
    dt[:, 0] = 0
    hidden = [torch.zeros(3, n) for n in [70, 35]]
    with torch.no_grad():
        for t in range(sequence.shape[1]):
            value = sequence[:, t]
            for index, cell in enumerate(cells):
                value, hidden[index] = cell(value, hidden[index], dt[:, t])
    arrays.update(sequence=sequence.numpy(), sequence_dt=dt.numpy(), sequence_output=hidden[-1].numpy(),
                  classifier_weight=classifier.weight.detach().numpy(), classifier_bias=classifier.bias.detach().numpy())
    np.savez(target, **arrays)
    suffix = "" if args.seed == 1 else f"_seed{args.seed}"
    (out / f"ncps_torch_cfc_cell_snapshot{suffix}.py").write_text(inspect.getsource(CfCCell))
    (out / f"reference{suffix}.json").write_text(json.dumps({"seed": args.seed, "features": args.features, "torch": torch.__version__, "ncps": version("ncps"),
        "source": inspect.getfile(CfCCell), "hidden_sizes": [70, 35], "backbone_units": 64,
        "backbone_layers": 1, "mode": "default", "activation": "lecun_tanh",
        "dropout": 0.0, "time_unit": "seconds", "first_delta": 0,
        "parameters_cells_and_classifier": sum(p.numel() for m in [*cells, classifier] for p in m.parameters()),
        "note": "Exact PyTorch source used by src/models/cfc.py; TF adapter checked with shared weights and gradients"}, indent=2) + "\n")
    print(target)


if __name__ == "__main__":
    main()
