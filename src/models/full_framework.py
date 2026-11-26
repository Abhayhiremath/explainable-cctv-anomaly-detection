import torch
import torch.nn as nn
from src.spatial.backbone import SpatialFeatureExtractor
from src.fusion.fusion_module import MultimodalFusionModule
from src.temporal.temporal_model import AdaptiveTemporalModel
from src.uncertainty.mc_dropout import UncertaintyAwareHead


class ExplainableAnomalyFramework(nn.Module):
    """
    End-to-end Spatio-Temporal Multimodal Explainable & Uncertainty-Aware
    framework for real-time CCTV abnormal human activity detection.
    """
    def __init__(self, model_cfg: dict):
        super().__init__()
        sp_cfg = model_cfg["spatial"]
        fu_cfg = model_cfg["fusion"]
        tm_cfg = model_cfg["temporal"]

        # Objective 1: Shared spatial CNN/ViT + attention localization
        self.spatial_extractor = SpatialFeatureExtractor(
            backbone_name=sp_cfg["backbone"],
            pretrained=sp_cfg["pretrained"],
            feature_dim=sp_cfg["feature_dim"],
            freeze_backbone=sp_cfg["freeze_backbone"],
            use_spatial_attention=sp_cfg["use_spatial_attention"],
        )

        # Objective 3: Intelligent multimodal fusion (RGB + Motion)
        self.fusion = MultimodalFusionModule(
            rgb_dim=sp_cfg["feature_dim"],
            motion_dim=sp_cfg["feature_dim"],
            fused_dim=fu_cfg["fused_dim"],
            fusion_type=fu_cfg["fusion_type"],
        )

        # Objective 2: Adaptive temporal learning
        self.temporal = AdaptiveTemporalModel(
            input_dim=fu_cfg["fused_dim"],
            hidden_dim=tm_cfg["hidden_dim"],
            architecture=tm_cfg["architecture"],
            num_layers=tm_cfg["num_layers"],
            num_heads=tm_cfg["num_heads"],
            dropout=tm_cfg["dropout"],
            adaptive_window=tm_cfg["adaptive_window"],
        )

        # Objective 5: Uncertainty-aware decision head
        self.head = UncertaintyAwareHead(
            in_dim=tm_cfg["hidden_dim"],
            dropout=tm_cfg["dropout"],
        )

    def forward(self, rgb: torch.Tensor, motion: torch.Tensor):
        rgb_feat, rgb_attn = self.spatial_extractor(rgb)
        motion_feat, motion_attn = self.spatial_extractor(motion)

        fused = self.fusion(rgb_feat, motion_feat)
        seq_out, clip_out, temp_weights = self.temporal(fused)
        logit = self.head(clip_out)

        return {
            "logit": logit,
            "rgb_attn": rgb_attn,          # Spatial localization maps (for XAI)
            "motion_attn": motion_attn,
            "temp_weights": temp_weights,  # Temporal importance weights (for XAI)
            "clip_embedding": clip_out,
        }