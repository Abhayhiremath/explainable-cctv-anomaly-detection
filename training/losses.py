import torch
import torch.nn as nn


class AnomalyDetectionLoss(nn.Module):
    """
    Combined loss for Spatio-Temporal Anomaly Detection:
    1. BCEWithLogitsLoss for normal vs. abnormal classification.
    2. Temporal smoothness regularization on adaptive temporal weights.
    """
    def __init__(self, pos_weight: float = 1.0, smooth_lambda: float = 0.01):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight], dtype=torch.float32)
        )
        self.smooth_lambda = smooth_lambda

    def forward(self, logit: torch.Tensor, target: torch.Tensor, temp_weights: torch.Tensor):
        if self.bce.pos_weight.device != logit.device:
            self.bce.pos_weight = self.bce.pos_weight.to(logit.device)

        cls_loss = self.bce(logit, target)

        # Temporal smoothness: penalize erratic jumps between adjacent frame weights
        # temp_weights: [B, T, 1]
        if temp_weights is not None and temp_weights.size(1) > 1:
            diff = temp_weights[:, 1:, :] - temp_weights[:, :-1, :]
            smooth_loss = torch.mean(diff ** 2)
        else:
            smooth_loss = torch.tensor(0.0, device=logit.device)

        total_loss = cls_loss + self.smooth_lambda * smooth_loss
        return total_loss, cls_loss.item(), smooth_loss.item()