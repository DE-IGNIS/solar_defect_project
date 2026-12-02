import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Multi-class Focal Loss for addressing class imbalance."""

    def __init__(self, gamma=2.0, alpha=None, reduction="mean"):
        super().__init__()
        self.gamma = float(gamma)
        self.reduction = reduction
        if alpha is not None:
            self.register_buffer(
                "alpha",
                torch.as_tensor(alpha, dtype=torch.float32),
            )
        else:
            self.alpha = None

    def forward(self, logits, targets):
        logits_fp32 = logits.float()
        log_probs = F.log_softmax(logits_fp32, dim=-1)
        log_pt = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        pt = log_pt.exp()

        focal_factor = (1.0 - pt).clamp(min=0.0) ** self.gamma
        loss = -focal_factor * log_pt

        if self.alpha is not None:
            alpha_t = self.alpha.to(logits_fp32.device).gather(dim=0, index=targets)
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def build_criterion(loss_name="ce", class_weights=None, gamma=2.0):
    """Create the training loss function."""
    if loss_name == "ce":
        return nn.CrossEntropyLoss(weight=class_weights)
    if loss_name == "focal":
        return FocalLoss(gamma=gamma, alpha=None)
    if loss_name == "focal_weighted":
        return FocalLoss(gamma=gamma, alpha=class_weights)
    raise ValueError(f"Unsupported loss_name: {loss_name}")
