import torch
from torch import nn
from torch.utils.data import DataLoader

from .metrics import accuracy, macro_f1_score, weighted_classification_metrics


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_labels = []
    all_predictions = []
    num_classes = 0

    for batch in dataloader:
        signals = batch["signals"].to(device)
        delta_times = batch["delta_times"].to(device)
        # Die Modelle brauchen die echte Laenge, um Padding zu ignorieren.
        lengths = batch["length"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        logits = model(signals, delta_times, lengths)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()
        predictions = logits.argmax(dim=1)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += int((predictions == labels).sum().item())
        total_samples += batch_size
        num_classes = logits.shape[1]
        all_labels.append(labels.detach().cpu())
        all_predictions.append(predictions.detach().cpu())

    labels_tensor = torch.cat(all_labels)
    predictions_tensor = torch.cat(all_predictions)

    return {
        "loss": total_loss / total_samples,
        "accuracy": accuracy(total_correct, total_samples),
        "f1_macro": macro_f1_score(
            labels_tensor,
            predictions_tensor,
            num_classes=num_classes,
        ),
        **weighted_classification_metrics(
            labels_tensor, predictions_tensor, num_classes=num_classes
        ),
    }
