import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleTemporalNet(nn.Module):
    """Captures short-, medium-, and long-range temporal anomalies using dilated 1D convs."""
    def __init__(self, in_dim: int = 768, hidden_dim: int = 512, dropout: float = 0.3):
        super().__init__()
        self.conv1 = nn.Conv1d(in_dim, hidden_dim // 4, kernel_size=3, padding=1, dilation=1)
        self.conv2 = nn.Conv1d(in_dim, hidden_dim // 4, kernel_size=3, padding=2, dilation=2)
        self.conv3 = nn.Conv1d(in_dim, hidden_dim // 4, kernel_size=3, padding=4, dilation=4)
        self.conv_local = nn.Conv1d(in_dim, hidden_dim // 4, kernel_size=1)
        self.proj = nn.Conv1d(hidden_dim, in_dim, kernel_size=1)
        self.norm = nn.LayerNorm(in_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, T, D)
        xt = x.transpose(1, 2)  # (B, D, T)
        out = torch.cat([
            F.relu(self.conv1(xt)),
            F.relu(self.conv2(xt)),
            F.relu(self.conv3(xt)),
            F.relu(self.conv_local(xt)),
        ], dim=1)
        out = self.drop(self.proj(out)).transpose(1, 2)
        return self.norm(x + out)


class RTFMAnomalyModel(nn.Module):
    def __init__(self, feat_dim: int = 768, dropout: float = 0.5):
        super().__init__()
        self.mtn = MultiScaleTemporalNet(feat_dim, hidden_dim=512, dropout=0.3)
        self.fc1 = nn.Linear(feat_dim, 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, T, D)
        feats = self.mtn(x)                         # (B, T, D)
        magnitudes = torch.norm(feats, p=2, dim=-1) # (B, T) L2 feature magnitude

        h = self.drop(F.relu(self.fc1(feats)))
        h = self.drop(F.relu(self.fc2(h)))
        scores = torch.sigmoid(self.fc3(h)).squeeze(-1)  # (B, T)
        return scores, magnitudes, feats

    def predict_with_uncertainty(self, x, mc_samples: int = 10):
        """MC Dropout inference for uncertainty-aware false alarm reduction."""
        self.train()  # Keep dropout active
        preds = []
        with torch.no_grad():
            for _ in range(mc_samples):
                scores, _, _ = self.forward(x)
                preds.append(scores)
        self.eval()
        stacked = torch.stack(preds, dim=0)  # (MC, B, T)
        return stacked.mean(dim=0), stacked.std(dim=0)