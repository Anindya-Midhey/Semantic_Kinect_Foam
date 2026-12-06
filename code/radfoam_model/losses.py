import torch
from torch import nn

IGNORE_LABEL = 255  # segments that could not be linked to a global object (see tools/relabel_consistent.py)


def normalized_cross_entropy_loss(logits: torch.Tensor, gt_labels: torch.Tensor, num_classes: int):
    gt_labels = gt_labels.long()
    valid = gt_labels != IGNORE_LABEL
    if not valid.any():
        return logits.sum() * 0.0
    criterion = nn.CrossEntropyLoss(reduction='mean', ignore_index=IGNORE_LABEL)
    loss = criterion(logits, gt_labels)
    loss /= torch.log(torch.tensor(num_classes, dtype=torch.float32, device=logits.device))
    return loss
