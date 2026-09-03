"""
Multi-class Focal Loss for handling PlantDoc class imbalance.

Reference: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Multi-class Focal Loss.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        gamma   (float): Focusing parameter. gamma=0 reduces to weighted CE.
        weight  (Tensor | None): Per-class weights (shape: [num_classes]).
                                 Pass compute_class_weights() output here.
        reduction (str): 'mean' | 'sum' | 'none'
    """

    def __init__(
        self,
        gamma: float = 2.0,
        weight: torch.Tensor | None = None,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma     = gamma
        self.weight    = weight
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits  (Tensor): [N, C] raw (unnormalised) class scores.
            targets (Tensor): [N]   integer class indices.
        Returns:
            Scalar loss (if reduction != 'none').
        """
        log_p   = F.log_softmax(logits, dim=-1)          # [N, C]
        p       = log_p.exp()                             # [N, C]

        # Gather the log-prob and prob of the correct class
        log_pt  = log_p.gather(1, targets.view(-1, 1)).squeeze(1)   # [N]
        pt      = p.gather(1,     targets.view(-1, 1)).squeeze(1)   # [N]

        # Focal modulation
        focal_term = (1.0 - pt).pow(self.gamma)
        loss       = -focal_term * log_pt                # [N]

        # Per-class weights (alpha)
        if self.weight is not None:
            w    = self.weight.to(logits.device)
            loss = loss * w[targets]

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss   # 'none'
