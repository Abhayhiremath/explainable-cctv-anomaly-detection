import torch
import torch.nn as nn


class UncertaintyAwareHead(nn.Module):
    """
    Objective 5: Classification head with Monte Carlo Dropout for
    epistemic uncertainty estimation.
    """
    def __init__(self, in_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_dim, in_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(in_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Returns raw anomaly logit of shape [B]
        return self.net(x).squeeze(-1)


def enable_mc_dropout(model: nn.Module):
    """Keeps Dropout layers active during evaluation for MC sampling."""
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()


@torch.no_grad()
def predict_with_uncertainty(
    model: nn.Module,
    rgb: torch.Tensor,
    motion: torch.Tensor,
    mc_samples: int = 10,
    anomaly_threshold: float = 0.5,
    max_uncertainty: float = 0.15,
):
    """
    Runs multiple stochastic forward passes to estimate anomaly probability,
    epistemic uncertainty (std), and suppresses low-confidence false alarms.
    """
    model.eval()
    enable_mc_dropout(model)

    probs = []
    for _ in range(mc_samples):
        out = model(rgb, motion)
        probs.append(torch.sigmoid(out["logit"]))

    probs_stack = torch.stack(probs, dim=0)  # [mc_samples, B]
    mean_prob = probs_stack.mean(dim=0)      # [B]
    uncertainty = probs_stack.std(dim=0)     # [B]

    # Decision filter: trigger alarm only if score is high AND uncertainty is low
    is_anomaly = (mean_prob >= anomaly_threshold) & (uncertainty <= max_uncertainty)
    needs_review = (mean_prob >= anomaly_threshold) & (uncertainty > max_uncertainty)

    return {
        "anomaly_score": mean_prob,
        "uncertainty": uncertainty,
        "is_anomaly": is_anomaly,
        "needs_review": needs_review,
    }