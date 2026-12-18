"""Loss functions shared by the experiment runners."""

import torch
from torch import nn
from torch.nn import functional as F


class FocalLoss(nn.Module):
    """Multi-class focal loss without class-frequency weighting."""

    def __init__(self, gamma: float = 2.0) -> None:
        super().__init__()
        if gamma < 0.0:
            raise ValueError("gamma must be non-negative")
        self.gamma = float(gamma)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        cross_entropy = F.cross_entropy(logits, targets, reduction="none")
        correct_class_probability = torch.exp(-cross_entropy)
        modulation = (1.0 - correct_class_probability).pow(self.gamma)
        return (modulation * cross_entropy).mean()
