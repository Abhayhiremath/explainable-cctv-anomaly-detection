import torch
import torch.nn as nn


class SpatialAttentionLocalization(nn.Module):
    """
    Channel + Spatial Attention module for localizing anomalous regions
    in CCTV frames (supports Objective 1 & Objective 4).
    """
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        mid_channels = max(in_channels // reduction, 8)

        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, in_channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor):
        ca = self.channel_att(x)
        x = x * ca

        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        spatial_map = self.spatial_att(torch.cat([avg_map, max_map], dim=1))

        attended = x * spatial_map
        return attended, spatial_map