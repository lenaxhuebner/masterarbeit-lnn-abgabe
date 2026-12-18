"""Composition of a frame-wise feature encoder and a temporal classifier."""

import torch
from torch import nn


class EncoderTemporalClassifier(nn.Module):
    """Apply an encoder per frame before processing the resulting sequence.

    Both components keep their own responsibilities: ``encoder`` maps an input
    tensor of shape ``(batch, frames, input_features)`` to encoded frame features,
    while ``temporal_model`` consumes the encoded sequence together with the
    original time differences and sequence lengths and returns class logits.

    The wrapper deliberately does not alter ``delta_times`` or ``lengths``.  An
    encoded feature at frame ``t`` therefore remains associated with exactly the
    same measurement time as the original CSI frame.
    """

    def __init__(
        self,
        encoder: nn.Module,
        temporal_model: nn.Module,
        temporal_feature_encoder: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(encoder, nn.Module):
            raise TypeError("encoder must be a torch.nn.Module")
        if not isinstance(temporal_model, nn.Module):
            raise TypeError("temporal_model must be a torch.nn.Module")

        self.encoder = encoder
        self.temporal_model = temporal_model
        self.temporal_feature_encoder = temporal_feature_encoder

    def forward(
        self,
        signals: torch.Tensor,
        delta_times: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if signals.ndim != 3:
            raise ValueError(
                "signals must have shape (batch, frames, input_features)"
            )
        if delta_times.ndim != 2 or delta_times.shape != signals.shape[:2]:
            raise ValueError(
                "delta_times must have shape (batch, frames) matching signals"
            )
        if lengths is not None and (
            lengths.ndim != 1 or lengths.shape[0] != signals.shape[0]
        ):
            raise ValueError("lengths must contain one value per batch item")

        encoded_signals = self.encoder(signals)
        if encoded_signals.ndim != 3:
            raise ValueError(
                "encoder output must have shape (batch, frames, features)"
            )
        if encoded_signals.shape[:2] != signals.shape[:2]:
            raise ValueError(
                "encoder must preserve the batch and frame dimensions"
            )

        if self.temporal_feature_encoder is not None:
            encoded_signals = self.temporal_feature_encoder(
                encoded_signals,
                lengths,
            )
            if (
                encoded_signals.ndim != 3
                or encoded_signals.shape[:2] != signals.shape[:2]
            ):
                raise ValueError(
                    "temporal feature encoder must preserve batch and frame dimensions"
                )

        return self.temporal_model(encoded_signals, delta_times, lengths)
