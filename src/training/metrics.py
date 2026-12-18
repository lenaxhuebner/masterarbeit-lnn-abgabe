import torch


def accuracy(correct: int, total: int) -> float:
    if total == 0:
        return 0.0
    return correct / total


def macro_f1_score(
    targets: torch.Tensor,
    predictions: torch.Tensor,
    num_classes: int,
) -> float:
    """Compute macro F1 over all classes without requiring sklearn."""
    if targets.numel() == 0:
        return 0.0

    f1_scores = []
    for class_idx in range(num_classes):
        true_positive = int(
            ((predictions == class_idx) & (targets == class_idx)).sum().item()
        )
        false_positive = int(
            ((predictions == class_idx) & (targets != class_idx)).sum().item()
        )
        false_negative = int(
            ((predictions != class_idx) & (targets == class_idx)).sum().item()
        )

        precision_denominator = true_positive + false_positive
        recall_denominator = true_positive + false_negative
        precision = (
            true_positive / precision_denominator
            if precision_denominator > 0
            else 0.0
        )
        recall = (
            true_positive / recall_denominator
            if recall_denominator > 0
            else 0.0
        )

        if precision + recall == 0:
            f1_scores.append(0.0)
        else:
            f1_scores.append(2 * precision * recall / (precision + recall))

    return float(sum(f1_scores) / len(f1_scores))


def weighted_classification_metrics(
    targets: torch.Tensor,
    predictions: torch.Tensor,
    num_classes: int,
) -> dict[str, float]:
    """Return support-weighted precision, recall, and F1."""
    total = int(targets.numel())
    if total == 0:
        return {"precision_weighted": 0.0, "recall_weighted": 0.0, "f1_weighted": 0.0}
    precision_sum = recall_sum = f1_sum = 0.0
    for class_idx in range(num_classes):
        target_mask = targets == class_idx
        prediction_mask = predictions == class_idx
        support = int(target_mask.sum().item())
        true_positive = int((target_mask & prediction_mask).sum().item())
        predicted = int(prediction_mask.sum().item())
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
        precision_sum += support * precision
        recall_sum += support * recall
        f1_sum += support * f1
    return {
        "precision_weighted": precision_sum / total,
        "recall_weighted": recall_sum / total,
        "f1_weighted": f1_sum / total,
    }
