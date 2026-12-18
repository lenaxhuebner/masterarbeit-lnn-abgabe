import pytest
import torch
from torch.nn import functional as F

from src.training import FocalLoss


def test_focal_gamma_zero_matches_cross_entropy() -> None:
    logits = torch.tensor([[2.0, 0.0], [0.5, 1.5]])
    targets = torch.tensor([0, 1])

    actual = FocalLoss(gamma=0.0)(logits, targets)

    torch.testing.assert_close(actual, F.cross_entropy(logits, targets))


def test_focal_loss_reduces_weight_of_easy_examples() -> None:
    easy_logits = torch.tensor([[5.0, 0.0]])
    hard_logits = torch.tensor([[0.6, 0.4]])
    target = torch.tensor([0])
    focal = FocalLoss(gamma=2.0)

    easy_ratio = focal(easy_logits, target) / F.cross_entropy(easy_logits, target)
    hard_ratio = focal(hard_logits, target) / F.cross_entropy(hard_logits, target)

    assert easy_ratio < hard_ratio


def test_focal_loss_rejects_negative_gamma() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        FocalLoss(gamma=-1.0)
