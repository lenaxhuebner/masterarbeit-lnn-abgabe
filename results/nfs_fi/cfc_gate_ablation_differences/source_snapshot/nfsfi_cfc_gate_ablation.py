"""Structural controls of the ncps default CfC gate, with unused heads removed."""
import torch
from ncps.torch import CfCCell


class AblatedCfCCell(CfCCell):
    def __init__(self, *args, gate_ablation, **kwargs):
        super().__init__(*args, **kwargs)
        if gate_ablation not in ('no_time', 'fixed_half'):
            raise ValueError(gate_ablation)
        if self.mode != 'default' or self.sparsity_mask is not None:
            raise ValueError('Gate controls require the dense default CfC')
        self.gate_ablation = gate_ablation
        # Initialize identically to the full cell, then remove unused heads.
        # No inactive parameters are counted as model capacity.
        del self.time_a
        if gate_ablation == 'fixed_half':
            del self.time_b

    def forward(self, input, hx, ts):
        x = torch.cat([input, hx], dim=1)
        if self.backbone_layers > 0:
            x = self.backbone(x)
        f1 = self.tanh(self.ff1(x))
        f2 = self.tanh(self.ff2(x))
        gate = self.sigmoid(self.time_b(x)) if self.gate_ablation == 'no_time' else .5
        state = (1 - gate) * f1 + gate * f2
        return state, state
