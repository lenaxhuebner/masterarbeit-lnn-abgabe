"""NFS-Fi temporal cells with the same64-channel interface and masked mean readout."""
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from ncps.torch import LTCCell, WiredCfCCell
from ncps.wirings import AutoNCP, FullyConnected


def build_cell(kind):
    if kind == 'cfc_autoncp':
        wiring = AutoNCP(units=128, output_size=64, sparsity_level=.2, seed=22222)
        cell = WiredCfCCell(input_size=64, wiring=wiring, mode='default')
        metadata = dict(cell='ncps.torch.WiredCfCCell', state_size=128, output_size=64,
            wiring='AutoNCP', wiring_seed=22222, sparsity_level=.2,
            layer_sizes=cell.layer_sizes, time_unit='native seconds', first_delta=0,
            outputs='64 motor features, masked mean, existing64->32->32->10 head',
            masks='Official masks apply to ff1/ff2; time gate projections remain dense as in ncps')
    elif kind == 'ltc':
        cell = LTCCell(wiring=FullyConnected(64), in_features=64,
            input_mapping='affine', output_mapping=None, ode_unfolds=6,
            implicit_param_constraints=True)
        metadata = dict(cell='ncps.torch.LTCCell', state_size=64, output_size=64,
            wiring='FullyConnected', ode_unfolds=6, implicit_param_constraints=True,
            input_mapping='affine', output_mapping=None, time_unit='native seconds',
            first_delta='Stored0; internally clamp_min1e-6 to avoid division by zero',
            outputs='Raw64-dimensional state, masked mean, existing64->32->32->10 head',
            activation_checkpointing='Each valid timestep during gradient-enabled training; full gradient retained, no truncation')
    else:
        raise ValueError(kind)
    return cell, metadata


def pool_sequence(cell, kind, encoded, dt, lengths, training):
    h = encoded.new_zeros(encoded.shape[0], cell.state_size)
    pooled = encoded.new_zeros(encoded.shape[0], 64)
    for step in range(int(lengths.max().item())):
        inp = encoded[:, step]
        elapsed = dt[:, step:step+1]
        if kind == 'ltc':
            elapsed = elapsed.clamp_min(1e-6)
            def update(inputs, previous, interval):
                return cell(inputs, previous, interval)[1]
            if training and torch.is_grad_enabled():
                candidate = checkpoint(update, inp, h, elapsed, use_reentrant=False)
            else:
                candidate = update(inp, h, elapsed)
            output = candidate
        else:
            output, candidate = cell(inp, h, elapsed)
        valid = (step < lengths).unsqueeze(1)
        h = torch.where(valid, candidate, h)
        pooled = pooled + torch.where(valid, output, torch.zeros_like(output))
    return pooled / lengths[:, None]


def parameter_audit(model, kind):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    masked = 0
    cell = model.model.gru
    if kind == 'cfc_autoncp':
        for layer in cell._layers:
            masked += 2 * int((layer.sparsity_mask == 0).sum())
    else:
        for name in ['sparsity_mask', 'sensory_sparsity_mask']:
            masked += 4 * int((cell._params[name] == 0).sum())
    return dict(registered_parameters=total,trainable_parameters=trainable,
        fixed_parameters=total-trainable,masked_trainable_coefficients=masked,
        structurally_unmasked_trainable_parameters=trainable-masked,
        note='Masked ff weights are excluded from the unmasked count. Input-dependent zero gradients or an always-zero input channel are not subtracted. Not parameter-matched to dense CfC/GRU.')
