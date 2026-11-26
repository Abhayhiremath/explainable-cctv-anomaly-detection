import torch
import torch.nn as nn
import timm
from src.spatial.attention_loc import SpatialAttentionLocalization


class SpatialFeatureExtractor(nn.Module):
    """
    Objective 1: Spatial feature extraction using CNN/ViT
    with attention-based anomaly localization.
    """
    def __init__(
        self,
        backbone_name: str = "mobilenetv3_large_100",
        pretrained: bool = True,
        feature_dim: int = 512,
        freeze_backbone: bool = True,
        use_spatial_attention: bool = True,
    ):
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(-1,)
        )

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        in_channels = self.backbone.feature_info.channels()[-1]
        self.use_spatial_attention = use_spatial_attention
        self.attention = SpatialAttentionLocalization(in_channels) if use_spatial_attention else None

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Sequential(
            nn.Linear(in_channels, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor):
        is_sequence = x.ndim == 5
        if is_sequence:
            b, t, c, h, w = x.shape
            x = x.view(b * t, c, h, w)

        feat_map = self.backbone(x)[-1]

        if self.use_spatial_attention:
            feat_map, attn_map = self.attention(feat_map)
        else:
            attn_map = None

        pooled = self.pool(feat_map).flatten(1)
        features = self.proj(pooled)

        if is_sequence:
            features = features.view(b, t, -1)
            if attn_map is not None:
                _, _, ah, aw = attn_map.shape
                attn_map = attn_map.view(b, t, 1, ah, aw)

        return features, attn_map