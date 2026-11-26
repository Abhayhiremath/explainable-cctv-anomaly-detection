import torch
import torch.nn as nn


class MultimodalFusionModule(nn.Module):
    """
    Objective 3: Intelligent multimodal fusion framework combining
    RGB spatial cues and motion (optical flow / frame-diff) cues.
    """
    def __init__(
        self,
        rgb_dim: int = 512,
        motion_dim: int = 512,
        fused_dim: int = 256,
        fusion_type: str = "cross_attention",
        num_heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.fusion_type = fusion_type.lower()

        self.rgb_proj = nn.Sequential(
            nn.Linear(rgb_dim, fused_dim),
            nn.LayerNorm(fused_dim),
            nn.ReLU(inplace=True),
        )
        self.motion_proj = nn.Sequential(
            nn.Linear(motion_dim, fused_dim),
            nn.LayerNorm(fused_dim),
            nn.ReLU(inplace=True),
        )

        if self.fusion_type == "cross_attention":
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=fused_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.norm = nn.LayerNorm(fused_dim)
            self.out_proj = nn.Sequential(
                nn.Linear(fused_dim * 2, fused_dim),
                nn.LayerNorm(fused_dim),
                nn.ReLU(inplace=True),
            )
        elif self.fusion_type == "gated":
            self.gate = nn.Sequential(
                nn.Linear(fused_dim * 2, fused_dim),
                nn.Sigmoid(),
            )
        else:
            raise ValueError(f"Unsupported fusion type: {fusion_type}")

    def forward(self, rgb_feat: torch.Tensor, motion_feat: torch.Tensor):
        r = self.rgb_proj(rgb_feat)
        m = self.motion_proj(motion_feat)

        if self.fusion_type == "cross_attention":
            attn_out, _ = self.cross_attn(query=r, key=m, value=m)
            r_enhanced = self.norm(r + attn_out)
            fused = self.out_proj(torch.cat([r_enhanced, m], dim=-1))
        else:
            g = self.gate(torch.cat([r, m], dim=-1))
            fused = g * r + (1.0 - g) * m

        return fused