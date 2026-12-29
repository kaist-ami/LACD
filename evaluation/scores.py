"""Point-pooled nuScenes segmentation and depth metrics."""

import math

import torch
from readout import project

WEATHER = ("day-clear", "day-rain", "night")
# Appendix C.3 excludes bus, construction vehicle and trailer from the night mean.
NIGHT_CLASSES = [i for i in range(1, 17) if i not in (3, 5, 9)]


def _miou(matrix, split="full"):
    """Average foreground IoUs, ignoring ground-truth ID 0."""
    matrix = matrix.float()
    matrix[0] = 0
    correct = matrix.diagonal()
    union = matrix.sum(0) + matrix.sum(1) - correct
    # SLidR counts empty unions as IoU 1.
    iou = torch.where(union > 0, correct / union, 1.0)
    scored = iou[NIGHT_CLASSES] if split == "night" else iou[1:]
    return 100 * scored.mean().item()


def _grouped(totals):
    data = totals.cpu()
    return {"full": data.sum(dim=0), **dict(zip(WEATHER, data))}


@torch.no_grad()
def evaluate(model, source, labels, depth, device):
    """Use the ordered validation loader and one weather ID per keyframe."""
    model.eval()
    points = torch.zeros(3, dtype=torch.long, device=device)
    squared = torch.zeros(3, dtype=torch.float64, device=device)
    confusion = torch.zeros((2, 3, 17, 17), dtype=torch.long, device=device)
    offset = 0
    for batch in source:
        pred, target = project(model, batch, depth, device)
        if not torch.isfinite(pred).all() or not torch.isfinite(target).all():
            raise ValueError("Non-finite validation prediction or target")
        counts = batch["len_batch"]
        groups = labels[offset:offset + len(counts)]
        offset += len(counts)
        if len(groups) != len(counts) or sum(counts) != len(target) or len(target) != len(pred):
            raise ValueError("Mismatched validation frames and projected points")
        if any(g not in range(3) for g in groups):
            raise ValueError("Expected weather IDs 0, 1 or 2")
        weather = torch.repeat_interleave(
            torch.as_tensor(groups, device=device),
            torch.as_tensor(counts, device=device),
            output_size=len(target),
        )
        points += torch.bincount(weather, minlength=3)
        if depth:
            errors = (pred - target).square()
            for i in range(3):
                squared[i] += errors[weather == i].double().sum()
        else:
            probabilities = pred.softmax(1)
            # Validation suppresses void predictions. Keep the alternate
            # convention as a diagnostic using exactly the same forward pass.
            raw = probabilities.argmax(1)
            probabilities[:, 0] = 0
            for hist, choice in zip(confusion, (probabilities.argmax(1), raw)):
                index = (weather * 17 + target) * 17 + choice
                hist += torch.bincount(index, minlength=hist.numel()).view_as(hist)

    samples = {k: int(v) for k, v in _grouped(points).items()}
    if offset != len(labels) or not all(samples.values()):
        raise ValueError("Incomplete validation set or empty weather subset")
    result = {"points": samples}
    if depth:
        result["rmse"] = {
            k: math.sqrt(total.item() / samples[k]) for k, total in _grouped(squared).items()
        }
    else:
        for key, hist in zip(("miou", "diagnostic_allow_void"), confusion):
            result[key] = {k: _miou(m, k) for k, m in _grouped(hist).items()}
    return result
