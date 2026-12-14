import torch
import torch.nn as nn
import torch.nn.functional as F


class RTFMLoss(nn.Module):
    def __init__(self, k: int = 3, margin: float = 100.0, alpha_smooth: float = 8e-4, alpha_sparse: float = 8e-4):
        super().__init__()
        self.k = k
        self.margin = margin
        self.alpha_smooth = alpha_smooth
        self.alpha_sparse = alpha_sparse
        self.bce = nn.BCELoss()

    def forward(self, abn_scores, nor_scores, abn_mags, nor_mags):
        # Select top-k segments by feature magnitude
        k = min(self.k, abn_mags.shape[1])
        abn_topk_mag, abn_idx = torch.topk(abn_mags, k, dim=1)
        nor_topk_mag, nor_idx = torch.topk(nor_mags, k, dim=1)

        # 1. Feature Magnitude Separation Loss
        mag_diff = abn_topk_mag.mean(dim=1) - nor_topk_mag.mean(dim=1)
        loss_mag = F.relu(self.margin - mag_diff).mean()

        # 2. Top-k MIL Binary Cross-Entropy Loss
        abn_topk_scores = torch.gather(abn_scores, 1, abn_idx).mean(dim=1)
        nor_topk_scores = torch.gather(nor_scores, 1, nor_idx).mean(dim=1)
        preds = torch.cat([abn_topk_scores, nor_topk_scores], dim=0)
        targets = torch.cat([torch.ones_like(abn_topk_scores), torch.zeros_like(nor_topk_scores)], dim=0)
        loss_bce = self.bce(preds.clamp(1e-6, 1 - 1e-6), targets)

        # 3. Temporal Smoothness & Sparsity (only on abnormal videos)
        loss_smooth = torch.mean((abn_scores[:, 1:] - abn_scores[:, :-1]) ** 2)
        loss_sparse = torch.mean(abn_scores)

        return loss_bce + 0.0001 * loss_mag + self.alpha_smooth * loss_smooth + self.alpha_sparse * loss_sparse